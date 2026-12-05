"""Tools: a safe calculator (AST only, never eval) and DuckDuckGo web search."""
from __future__ import annotations

import ast
import math
import operator
import re
import time
from concurrent.futures import ThreadPoolExecutor

from neuroroute import config
from neuroroute.clients import cache_get_json, cache_put_json

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "log": math.log, "log10": math.log10,
          "exp": math.exp, "sin": math.sin, "cos": math.cos, "tan": math.tan,
          "floor": math.floor, "ceil": math.ceil}
_CONSTS = {"pi": math.pi, "e": math.e}


class CalcError(ValueError):
    pass


def _normalise(expr: str) -> str:
    s = expr.strip().rstrip("?=. ")
    s = s.replace("×", "*").replace("÷", "/").replace("^", "**").replace("−", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)                      # 2,340 -> 2340
    s = re.sub(r"\$\s*(?=\d)", "", s)                               # $12 -> 12
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", s, flags=re.I)  # 17% of 2340
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)              # 15% -> (15/100)
    s = re.sub(r"\bsquare root of\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", s, flags=re.I)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*squared\b", r"(\1**2)", s, flags=re.I)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*cubed\b", r"(\1**3)", s, flags=re.I)
    s = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", s)                  # 3 x 4 -> 3*4
    return s


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > config.CALC_MAX_EXPONENT
                                             or abs(left) > 1e6 and abs(right) > 10):
            raise CalcError("exponent too large")
        result = _BIN_OPS[type(node.op)](left, right)
        if isinstance(result, (int, float)) and abs(result) > config.CALC_MAX_ABS_RESULT:
            raise CalcError("result too large")
        return result
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
            and not node.keywords and len(node.args) <= 2):
        return _FUNCS[node.func.id](*(_eval(a) for a in node.args))
    raise CalcError(f"unsupported expression: {type(node).__name__}")


def _format(value: float) -> str:
    if isinstance(value, bool):
        raise CalcError("unsupported result")
    if isinstance(value, int):
        return str(value)
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


def calculator(expr: str) -> str:
    """Evaluate arithmetic safely. Returns the result, or a string starting with 'error:'."""
    if not expr or len(expr) > config.CALC_MAX_EXPR_CHARS:
        return "error: empty or too long expression"
    try:
        tree = ast.parse(_normalise(expr), mode="eval")
        return _format(_eval(tree))
    except ZeroDivisionError:
        return "error: division by zero"
    except CalcError as exc:
        return f"error: {exc}"
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        return f"error: invalid expression ({type(exc).__name__})"


def web_search(query: str, n: int = 3) -> list[str]:
    """Top-n results as 'title — snippet (url)'. [] on any error or no results."""
    return web_search_detailed(query, n)[0]


def web_search_detailed(query: str, n: int = 3, backends: tuple[str, ...] | None = None
                        ) -> tuple[list[str], str]:
    """(results, backend that answered or "" / "cache:<backend>").

    Backends are tried once each, in order (default config.SEARCH_BACKENDS: Tavily, then
    ddgs auto), all inside config.SEARCH_TOTAL_TIMEOUT_SECONDS. Non-empty results are
    disk-cached like model calls (NEUROROUTE_NO_CACHE=1 disables); empty results are
    never cached, so a failed search is retried next time.
    """
    backends = tuple(backends or config.SEARCH_BACKENDS)
    payload = {"provider": "web_search", "query": query.strip(), "n": n}
    cached = cache_get_json(payload)
    if isinstance(cached, dict) and cached.get("results"):
        return list(cached["results"]), f"cache:{cached.get('backend', '?')}"
    results, backend = _search_live(query, n, backends)
    if results:
        cache_put_json(payload, {"results": results, "backend": backend})
    return results, backend


_search_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="search")


def _search_live(query: str, n: int, backends: tuple[str, ...]) -> tuple[list[str], str]:
    deadline = time.monotonic() + config.SEARCH_TOTAL_TIMEOUT_SECONDS
    for backend in backends:
        remaining = deadline - time.monotonic()
        if remaining <= 0.2:
            break
        future = _search_pool.submit(_search_backend, query, n, backend)
        try:
            results = future.result(timeout=remaining)
        except Exception:  # noqa: BLE001 - timeout or engine error -> next backend
            future.cancel()
            continue
        if results:
            return results, backend
    return [], ""


def _search_backend(query: str, n: int, backend: str) -> list[str]:
    try:
        if backend == "tavily":
            return _tavily(query, n)
        if backend.startswith("ddgs:"):
            return _ddgs(query, n, backend.split(":", 1)[1])
        return _ddgs(query, n, backend)
    except Exception:  # noqa: BLE001 - any failure means "no tool output"
        return []


def _snippet(text: str) -> str:
    text = " ".join((text or "").split())
    limit = config.SEARCH_SNIPPET_CHARS
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _format_results(rows: list[tuple[str, str, str]], n: int) -> list[str]:
    out, seen = [], set()
    for title, body, href in rows:
        title, body, href = title.strip(), _snippet(body), href.strip()
        key = href or (title, body)
        if not (title or body) or key in seen:
            continue
        seen.add(key)
        out.append(f"{title} — {body} ({href})" if href else f"{title} — {body}")
        if len(out) == n:
            break
    return out


def _tavily(query: str, n: int) -> list[str]:
    import os

    from dotenv import load_dotenv

    load_dotenv(config.ROOT / ".env")
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        return []
    from tavily import TavilyClient

    resp = TavilyClient(api_key=key).search(
        query, search_depth=config.TAVILY_SEARCH_DEPTH, max_results=n,
        timeout=config.TAVILY_TIMEOUT_SECONDS) or {}
    rows = [(r.get("title") or "", r.get("content") or "", r.get("url") or "") for r in resp.get("results", [])]
    return _format_results(rows, n)


def _ddgs(query: str, n: int, backend: str) -> list[str]:
    from ddgs import DDGS

    # Ask for a few extra: engines sometimes return the same page twice.
    results = DDGS(timeout=config.SEARCH_TIMEOUT_SECONDS).text(query, max_results=n + 2, backend=backend) or []
    rows = [(r.get("title") or "", r.get("body") or "", r.get("href") or "") for r in results]
    return _format_results(rows, n)
