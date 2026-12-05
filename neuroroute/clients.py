"""Groq + Gemini wrappers with timing, disk cache, rate limiting, retry and usage log.

Neither public function ever raises: failures come back as LLMResult(ok=False).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Callable

from dotenv import load_dotenv

from neuroroute import config


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    ms: float
    ok: bool
    error: str | None = None


# --- Rate limiter -------------------------------------------------------------

class RateLimiter:
    """Sliding 60 s window per model that counts requests AND tokens.

    `acquire(est_tokens)` blocks until a request with that many tokens fits under
    both limits, then reserves it. `record(slot, actual)` replaces the estimate
    with the real token count once the response arrives.
    """

    def __init__(
        self,
        rpm: int,
        tpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window: float = 60.0,
    ):
        self.rpm = rpm
        self.tpm = tpm
        self.window = window
        self._clock = clock
        self._sleep = sleep
        self._events: deque[list] = deque()  # [timestamp, tokens]
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._events and self._events[0][0] <= now - self.window:
            self._events.popleft()

    def _wait_needed(self, now: float, est: int) -> float:
        """Seconds until enough old events expire for a request of `est` tokens."""
        count = len(self._events)
        used = sum(e[1] for e in self._events)
        if count < self.rpm and used + est <= self.tpm:
            return 0.0
        for ts, tokens in self._events:
            count -= 1
            used -= tokens
            if count < self.rpm and used + est <= self.tpm:
                return max(ts + self.window - now, 0.0) + 0.01
        return self.window

    def acquire(self, est_tokens: int) -> list:
        est = max(0, min(int(est_tokens), self.tpm))  # one huge call must still fit
        while True:
            with self._lock:
                now = self._clock()
                self._prune(now)
                wait = self._wait_needed(now, est)
                if wait <= 0:
                    slot = [now, est]
                    self._events.append(slot)
                    return slot
            self._sleep(wait)

    def record(self, slot: list, actual_tokens: int) -> None:
        with self._lock:
            slot[1] = max(0, int(actual_tokens))


_limiters: dict[str, RateLimiter] = {}
_limiters_lock = threading.Lock()


def get_limiter(model: str) -> RateLimiter:
    with _limiters_lock:
        if model not in _limiters:
            limits = config.RATE_LIMITS.get(model, config.DEFAULT_RATE_LIMIT)
            _limiters[model] = RateLimiter(rpm=limits["rpm"], tpm=limits["tpm"])
        return _limiters[model]


# --- Disk cache ---------------------------------------------------------------

def _cache_key(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_get_json(payload: dict):
    """Cached JSON value for this request payload, or None (also when cache is off)."""
    if not config.cache_enabled():
        return None
    path = config.CACHE_DIR / f"{_cache_key(payload)}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def cache_put_json(payload: dict, value) -> None:
    if not config.cache_enabled():
        return
    try:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = config.CACHE_DIR / f"{_cache_key(payload)}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _cache_get(key: str) -> LLMResult | None:
    if not config.cache_enabled():
        return None
    path = config.CACHE_DIR / f"{key}.json"
    try:
        return LLMResult(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def _cache_put(key: str, result: LLMResult) -> None:
    if not config.cache_enabled() or not result.ok:
        return
    try:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = config.CACHE_DIR / f"{key}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


# --- Usage log ----------------------------------------------------------------

_usage_lock = threading.Lock()


def _log_usage(model: str, tokens_in: int, tokens_out: int, ms: float, ok: bool,
               error: str | None) -> None:
    """One line per real API attempt (cache hits are not logged)."""
    row = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "ms": round(ms, 1),
        "ok": ok,
        "error": error,
    }
    try:
        with _usage_lock, open(config.USAGE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass


# --- Error handling -----------------------------------------------------------

_sleep = time.sleep  # patched in tests


def _status(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def _is_daily_quota(exc: Exception) -> bool:
    msg = str(exc).lower()
    return _status(exc) == 429 and ("per day" in msg or "(rpd)" in msg or "(tpd)" in msg)


def _is_retryable(exc: Exception) -> bool:
    status = _status(exc)
    if status is not None:
        return status == 429 or status >= 500
    name = type(exc).__name__
    return "Connection" in name or "Timeout" in name


def _retry_after(exc: Exception) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        return float(headers.get("retry-after", 0))
    except (TypeError, ValueError):
        return 0.0


def _short(exc: Exception) -> str:
    status = _status(exc)
    text = f"{type(exc).__name__}: {exc}"
    if status is not None and str(status) not in text:
        text = f"{status} {text}"
    return text[:300]


def _call(model: str, est_tokens: int, do_call: Callable[[], tuple[str, int, int]]) -> LLMResult:
    """Rate-limit, time, retry and log one logical call. Never raises."""
    limiter = get_limiter(model)
    total_ms = 0.0
    last_error = "unknown error"
    for attempt in range(config.MAX_ATTEMPTS):
        slot = limiter.acquire(est_tokens)
        start = time.perf_counter()
        try:
            text, tokens_in, tokens_out = do_call()
        except Exception as exc:  # noqa: BLE001 - must never raise
            ms = (time.perf_counter() - start) * 1000
            total_ms += ms
            spent_in = getattr(exc, "tokens_in", 0) or 0
            spent_out = getattr(exc, "tokens_out", 0) or 0
            limiter.record(slot, spent_in + spent_out)
            last_error = _short(exc)
            _log_usage(model, spent_in, spent_out, ms, False, last_error)
            if _is_daily_quota(exc):
                return LLMResult("", 0, 0, total_ms, False, f"daily_quota_exhausted: {last_error}")
            if not _is_retryable(exc) or attempt == config.MAX_ATTEMPTS - 1:
                break
            delay = max(config.BACKOFF_SECONDS[attempt], _retry_after(exc))
            _sleep(min(delay, config.MAX_RETRY_AFTER_SECONDS))
            continue
        ms = (time.perf_counter() - start) * 1000
        total_ms += ms
        limiter.record(slot, tokens_in + tokens_out)
        _log_usage(model, tokens_in, tokens_out, ms, True, None)
        return LLMResult(text, tokens_in, tokens_out, total_ms, True, None)
    return LLMResult("", 0, 0, total_ms, False, last_error)


def _estimate_tokens(text_chars: int, max_tokens: int, extra: int = 0) -> int:
    return text_chars // 4 + max_tokens + extra


# --- Groq ---------------------------------------------------------------------

_groq_client = None
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class MissingKeyError(RuntimeError):
    pass


def _get_groq_client():
    global _groq_client
    if _groq_client is None:
        load_dotenv(config.ROOT / ".env")
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            raise MissingKeyError("GROQ_API_KEY missing")
        from groq import Groq

        # max_retries=0: our own loop owns retries so the rate limiter sees each try.
        _groq_client = Groq(api_key=key, max_retries=0, timeout=config.REQUEST_TIMEOUT_SECONDS)
    return _groq_client


def _final_text(content: str | None) -> str:
    """Only the final answer: drop any <think> block a model might still emit."""
    return _THINK_RE.sub("", content or "").strip()


def groq_chat(
    model: str,
    messages: list[dict],
    max_tokens: int = 512,
    json_mode: bool = False,
    temperature: float = 0.2,
    reasoning_effort: str | None = None,
) -> LLMResult:
    """`reasoning_effort` overrides the model default (tiers pass their own)."""
    params = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        **config.MODEL_PARAMS.get(model, {}),
    }
    if reasoning_effort is not None:
        params["reasoning_effort"] = reasoning_effort
    if json_mode:
        params["response_format"] = {"type": "json_object"}

    key = _cache_key({"provider": "groq", "model": model, "messages": messages, "params": params})
    cached = _cache_get(key)
    if cached is not None:
        return cached

    try:
        client = _get_groq_client()
    except MissingKeyError as exc:
        return LLMResult("", 0, 0, 0.0, False, str(exc))

    def do_call() -> tuple[str, int, int]:
        resp = client.chat.completions.create(model=model, messages=messages, **params)
        choice = resp.choices[0]
        text = _final_text(choice.message.content)
        usage = resp.usage
        tokens_in = getattr(usage, "prompt_tokens", 0) or 0
        tokens_out = getattr(usage, "completion_tokens", 0) or 0
        if not text and getattr(choice, "finish_reason", None) == "length":
            raise EmptyAnswerError(
                f"empty answer: max_tokens={max_tokens} used up before the final answer",
                tokens_in, tokens_out)
        return text, tokens_in, tokens_out

    chars = sum(len(str(m.get("content", ""))) for m in messages)
    result = _call(model, _estimate_tokens(chars, max_tokens), do_call)
    _cache_put(key, result)
    return result


class EmptyAnswerError(RuntimeError):
    """Model hit max_tokens while still reasoning: not retryable, ok=False."""

    def __init__(self, msg: str, tokens_in: int = 0, tokens_out: int = 0):
        super().__init__(msg)
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out


# --- Gemini -------------------------------------------------------------------

_gemini_client = None
VISION_UNAVAILABLE = "vision unavailable"


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        load_dotenv(config.ROOT / ".env")
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise MissingKeyError("GEMINI_API_KEY missing")
        from google import genai
        from google.genai import types

        _gemini_client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=config.REQUEST_TIMEOUT_SECONDS * 1000),
        )
    return _gemini_client


def _image_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
        return "image/heic"
    return "image/jpeg"


def gemini_vision(image_bytes: bytes, prompt: str) -> LLMResult:
    model = config.VISION
    max_tokens = config.VISION_MAX_TOKENS
    key = _cache_key({
        "provider": "gemini",
        "model": model,
        "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "prompt": prompt,
        "params": {"max_output_tokens": max_tokens, "thinking_level": config.VISION_THINKING_LEVEL,
                   "temperature": 0.2},
    })
    cached = _cache_get(key)
    if cached is not None:
        return cached

    try:
        client = _get_gemini_client()
    except MissingKeyError as exc:
        return LLMResult(f"{VISION_UNAVAILABLE}: {exc}", 0, 0, 0.0, False, str(exc))

    from google.genai import types

    def do_call() -> tuple[str, int, int]:
        resp = client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=_image_mime(image_bytes)), prompt],
            config=types.GenerateContentConfig(
                max_output_tokens=max_tokens,
                temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_level=config.VISION_THINKING_LEVEL),
            ),
        )
        usage = resp.usage_metadata
        tokens_in = getattr(usage, "prompt_token_count", 0) or 0
        tokens_out = (getattr(usage, "candidates_token_count", 0) or 0) + (
            getattr(usage, "thoughts_token_count", 0) or 0)
        return (resp.text or "").strip(), tokens_in, tokens_out

    # Gemini 3.5 Flash-Lite bills even a 32x32 PNG as ~1,100 input tokens (smoke, 2026-12-05).
    result = _call(model, _estimate_tokens(len(prompt), max_tokens, extra=1_100), do_call)
    _cache_put(key, result)
    return result
