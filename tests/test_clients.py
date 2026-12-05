from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import groq
import pytest

from neuroroute import clients, config
from neuroroute.clients import LLMResult, RateLimiter, gemini_vision, groq_chat

from conftest import chat_response

MSGS = [{"role": "user", "content": "capital of France?"}]


def rate_limit_error(message="Rate limit reached ... tokens per minute (TPM)", headers=None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request, headers=headers or {})
    return groq.RateLimitError(message, response=response, body=None)


# --- Plan-listed tests ----------------------------------------------------------

def test_groq_retry_then_fail(fake_groq, isolate):
    fake = fake_groq([rate_limit_error(), rate_limit_error(), rate_limit_error()])
    result = groq_chat(config.SMALL, MSGS)  # must not raise
    assert isinstance(result, LLMResult)
    assert result.ok is False
    assert "429" in result.error
    assert len(fake.calls) == 3
    assert isolate.sleeps == [1, 2]  # exponential backoff between the 3 tries


def test_cache_hit_skips_api(fake_groq):
    fake = fake_groq(chat_response("Paris."))
    first = groq_chat(config.SMALL, MSGS)
    second = groq_chat(config.SMALL, MSGS)
    assert len(fake.calls) == 1
    assert second == first
    assert first.ok and first.text == "Paris."


def test_rate_limiter_waits():
    now = [0.0]
    slept: list[float] = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    limiter = RateLimiter(rpm=2, tpm=1_000_000, clock=lambda: now[0], sleep=sleep)
    calls = []
    for _ in range(3):
        limiter.acquire(10)
        calls.append(now[0])
    assert slept, "third call should have waited"
    assert calls[0] == calls[1] == 0.0
    assert calls[2] >= 60.0  # waited for the first call to leave the 1-min window


# --- Extra coverage -------------------------------------------------------------

def test_rate_limiter_counts_tokens():
    now = [0.0]

    def sleep(s):
        now[0] += s

    limiter = RateLimiter(rpm=100, tpm=7_000, clock=lambda: now[0], sleep=sleep)
    limiter.acquire(4_000)
    now[0] = 10.0
    limiter.acquire(2_500)          # 6,500 used: fits
    now[0] = 20.0
    limiter.acquire(1_000)          # would be 7,500 > 7,000 -> waits until t=60
    assert now[0] >= 60.0


def test_rate_limiter_record_corrects_estimate():
    now = [0.0]

    def sleep(s):
        now[0] += s

    limiter = RateLimiter(rpm=100, tpm=7_000, clock=lambda: now[0], sleep=sleep)
    slot = limiter.acquire(6_000)   # estimate (prompt + max_tokens)
    limiter.record(slot, 500)       # real usage was much smaller
    limiter.acquire(5_000)          # 5,500 now fits without waiting
    assert now[0] == 0.0


def test_groq_chat_through_limiter_no_429(fake_groq, monkeypatch):
    now = [0.0]

    def sleep(s):
        now[0] += s

    monkeypatch.setitem(clients._limiters, config.SMALL,
                        RateLimiter(rpm=2, tpm=1_000_000, clock=lambda: now[0], sleep=sleep))
    fake = fake_groq(chat_response())
    for i in range(3):
        r = groq_chat(config.SMALL, [{"role": "user", "content": f"q{i}"}])
        assert r.ok
    assert len(fake.calls) == 3
    assert now[0] >= 60.0


def test_retry_then_success(fake_groq, isolate):
    fake = fake_groq([rate_limit_error(), chat_response("ok")])
    r = groq_chat(config.SMALL, MSGS)
    assert r.ok and r.text == "ok"
    assert len(fake.calls) == 2
    assert isolate.sleeps == [1]


def test_retry_after_header_respected(fake_groq, isolate):
    fake_groq([rate_limit_error(headers={"retry-after": "7"}), chat_response("ok")])
    assert groq_chat(config.SMALL, MSGS).ok
    assert isolate.sleeps == [7.0]


def test_daily_quota_not_retried(fake_groq, isolate):
    fake = fake_groq([rate_limit_error("Rate limit reached on requests per day (RPD)")])
    r = groq_chat(config.LARGE, MSGS)
    assert r.ok is False and r.error.startswith("daily_quota_exhausted")
    assert len(fake.calls) == 1 and isolate.sleeps == []


def test_non_retryable_error_fails_fast(fake_groq, isolate):
    request = httpx.Request("POST", "https://api.groq.com")
    err = groq.BadRequestError("bad", response=httpx.Response(400, request=request), body=None)
    fake = fake_groq([err])
    r = groq_chat(config.SMALL, MSGS)
    assert r.ok is False and len(fake.calls) == 1 and isolate.sleeps == []


def test_failures_are_not_cached(fake_groq):
    fake = fake_groq([rate_limit_error()] * 3 + [chat_response("later")])
    assert groq_chat(config.SMALL, MSGS).ok is False
    assert groq_chat(config.SMALL, MSGS).text == "later"
    assert len(fake.calls) == 4


def test_no_cache_env_disables_cache(fake_groq, monkeypatch):
    monkeypatch.setenv("NEUROROUTE_NO_CACHE", "1")
    fake = fake_groq(chat_response())
    groq_chat(config.SMALL, MSGS)
    groq_chat(config.SMALL, MSGS)
    assert len(fake.calls) == 2


def test_cache_key_depends_on_params(fake_groq):
    fake = fake_groq(chat_response())
    groq_chat(config.SMALL, MSGS, max_tokens=100)
    groq_chat(config.SMALL, MSGS, max_tokens=200)
    groq_chat(config.LARGE, MSGS, max_tokens=100)
    assert len(fake.calls) == 3


def test_reasoning_params_per_model(fake_groq):
    fake = fake_groq(chat_response())
    groq_chat(config.SMALL, MSGS)
    groq_chat(config.LARGE, MSGS)
    groq_chat(config.VERIFIER, MSGS, json_mode=True)
    small, large, verifier = fake.calls
    assert small["model"] == "openai/gpt-oss-20b"
    assert small["reasoning_effort"] == "low" and small["include_reasoning"] is False
    assert "reasoning_format" not in small
    assert large["model"] == "openai/gpt-oss-120b"
    assert large["reasoning_effort"] == "medium" and large["include_reasoning"] is False
    assert "reasoning_format" not in large
    assert verifier["model"] == "qwen/qwen3.8-27b"
    assert verifier["reasoning_effort"] == "none" and verifier["reasoning_format"] == "hidden"
    assert "include_reasoning" not in verifier
    assert verifier["response_format"] == {"type": "json_object"}


def test_reasoning_effort_override(fake_groq):
    fake = fake_groq(chat_response())
    for effort in ("low", "high"):
        groq_chat(config.LARGE, MSGS, reasoning_effort=effort)
    assert [c["reasoning_effort"] for c in fake.calls] == ["low", "high"]
    assert all(c["include_reasoning"] is False for c in fake.calls)


def test_reasoning_effort_is_part_of_cache_key(fake_groq):
    fake = fake_groq(chat_response())
    groq_chat(config.LARGE, MSGS, reasoning_effort="low")
    groq_chat(config.LARGE, MSGS, reasoning_effort="high")
    groq_chat(config.LARGE, MSGS, reasoning_effort="low")  # cache hit
    assert len(fake.calls) == 2


def test_think_tags_stripped(fake_groq):
    fake_groq(chat_response("<think>secret plan</think>\nParis."))
    assert groq_chat(config.VERIFIER, MSGS).text == "Paris."


def test_empty_answer_at_length_limit_is_failure(fake_groq):
    fake_groq(chat_response(content="", tokens_out=64, finish_reason="length"))
    r = groq_chat(config.SMALL, MSGS, max_tokens=64)
    assert r.ok is False and "max_tokens" in r.error


def test_usage_log_records_real_calls_only(fake_groq):
    fake_groq(chat_response(tokens_in=11, tokens_out=4))
    groq_chat(config.SMALL, MSGS)
    groq_chat(config.SMALL, MSGS)  # cache hit: not logged
    rows = [json.loads(l) for l in config.USAGE_LOG.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["model"] == config.SMALL
    assert (rows[0]["tokens_in"], rows[0]["tokens_out"], rows[0]["ok"]) == (11, 4, True)


def test_missing_groq_key(monkeypatch):
    def boom():
        raise clients.MissingKeyError("GROQ_API_KEY missing")

    monkeypatch.setattr(clients, "_get_groq_client", boom)
    r = groq_chat(config.SMALL, MSGS)
    assert r.ok is False and "GROQ_API_KEY" in r.error


# --- Gemini ---------------------------------------------------------------------

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


class FakeGemini:
    def __init__(self, text="A red square."):
        self.calls = 0
        self.text = text
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        return SimpleNamespace(
            text=self.text,
            usage_metadata=SimpleNamespace(prompt_token_count=270, candidates_token_count=6,
                                           thoughts_token_count=None),
        )


def test_gemini_vision_ok_and_cached(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(clients, "_get_gemini_client", lambda: fake)
    r1 = gemini_vision(PNG, "What colour?")
    r2 = gemini_vision(PNG, "What colour?")
    assert r1.ok and r1.text == "A red square." and (r1.tokens_in, r1.tokens_out) == (270, 6)
    assert r2 == r1 and fake.calls == 1
    assert fake.kwargs["model"] == "gemini-3.5-flash-lite"
    assert fake.kwargs["config"].thinking_config.thinking_level.value == "MINIMAL"
    assert fake.kwargs["config"].thinking_config.thinking_budget is None


def test_gemini_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(clients, "load_dotenv", lambda *a, **k: None)
    r = gemini_vision(PNG, "What colour?")
    assert r.ok is False and "vision unavailable" in r.text


def test_gemini_429_retries_then_fails(monkeypatch, isolate):
    class Err(Exception):
        code = 429

    calls = []

    def gen(**kwargs):
        calls.append(1)
        raise Err("RESOURCE_EXHAUSTED")

    monkeypatch.setattr(clients, "_get_gemini_client",
                        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=gen)))
    r = gemini_vision(PNG, "x")
    assert r.ok is False and len(calls) == 3 and isolate.sleeps == [1, 2]


@pytest.mark.parametrize("data,mime", [
    (b"\x89PNG\r\n\x1a\nxxxx", "image/png"),
    (b"\xff\xd8\xff\xe0", "image/jpeg"),
    (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
    (b"GIF89a....", "image/gif"),
])
def test_image_mime(data, mime):
    assert clients._image_mime(data) == mime
