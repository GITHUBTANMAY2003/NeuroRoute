from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from neuroroute import clients, config
from neuroroute.components import retrieval, tools, vision
from neuroroute.components.tools import calculator, web_search


# --- Calculator ---------------------------------------------------------------

def test_calculator():
    assert calculator("0.17*2340") == "397.8"
    out = calculator("__import__('os')")
    assert out.startswith("error")


def test_calculator_never_executes_code(tmp_path):
    marker = tmp_path / "pwned"
    for expr in [f"__import__('os').system('touch {marker}')", f"open('{marker}', 'w')",
                 "().__class__", "(lambda: 1)()", "[1,2][0]", "a.b", "exec('1')", "abs(x=1)"]:
        assert calculator(expr).startswith("error"), expr
    assert not marker.exists()


@pytest.mark.parametrize("expr,expected", [
    ("17% of 2340", "397.8"),
    ("2,340 * 0.17", "397.8"),
    ("(12.5 + 7.5) * 4", "80"),
    ("2^10", "1024"),
    ("3 x 4", "12"),
    ("sqrt(144) + 1", "13"),
    ("square root of 81", "9"),
    ("7 squared", "49"),
    ("-5 + 2", "-3"),
    ("10 / 4", "2.5"),
    ("$40.50 * 8.25%", "3.34125"),
    ("1/3", "0.3333333333"),
])
def test_calculator_values(expr, expected):
    assert calculator(expr) == expected


@pytest.mark.parametrize("expr", ["1/0", "10**1000", "9**9**9", "", "x" * 300, "2 +", "sqrt(-1)",
                                  "What is 17% of 2,340?"])  # prose -> Phase 4 extracts the expression
def test_calculator_rejects_bad_or_huge(expr):
    assert calculator(expr).startswith("error")


# --- Web search ---------------------------------------------------------------
# conftest blocks real Tavily calls; these tests install fakes for both backends.

class _FakeDDGS:
    def __init__(self, results=None, exc=None, **_):
        self._results, self._exc = results, exc

    def text(self, query, max_results=3, **kwargs):
        if self._exc:
            raise self._exc
        return self._results


def _install_ddgs(monkeypatch, factory):
    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS=factory))


class _FakeTavilyClient:
    calls: list[dict] = []
    response: dict | Exception = {}

    def __init__(self, api_key):
        self.api_key = api_key

    def search(self, query, **kwargs):
        _FakeTavilyClient.calls.append({"query": query, **kwargs})
        if isinstance(_FakeTavilyClient.response, Exception):
            raise _FakeTavilyClient.response
        return _FakeTavilyClient.response


def test_search_failure_returns_empty(monkeypatch):
    _install_ddgs(monkeypatch, lambda **k: _FakeDDGS(exc=RuntimeError("ratelimited")))
    assert web_search("anything") == []  # Tavily blocked + ddgs raises


def test_search_constructor_failure_returns_empty(monkeypatch):
    def boom(**_):
        raise ConnectionError("offline")

    _install_ddgs(monkeypatch, boom)
    assert web_search("anything") == []


def test_search_no_results_returns_empty(monkeypatch):
    _install_ddgs(monkeypatch, lambda **k: _FakeDDGS(results=None))
    assert web_search("anything") == []


def test_tavily_is_primary_basic_depth_short_timeout(monkeypatch):
    calls = []

    def fake_tavily(query, n):
        calls.append((query, n))
        return ["T — B (https://t)"]

    monkeypatch.setattr(tools, "_tavily", fake_tavily)
    _install_ddgs(monkeypatch, lambda **k: _FakeDDGS(exc=AssertionError("ddgs must not run")))
    results, backend = tools.web_search_detailed("latest news")
    assert results == ["T — B (https://t)"] and backend == "tavily" and calls == [("latest news", 3)]
    assert config.SEARCH_BACKENDS[0] == "tavily" and config.TAVILY_SEARCH_DEPTH == "basic"
    assert config.TAVILY_TIMEOUT_SECONDS <= 3


def test_tavily_client_call_and_formatting(monkeypatch):
    monkeypatch.setitem(sys.modules, "tavily", SimpleNamespace(TavilyClient=_FakeTavilyClient))
    _FakeTavilyClient.calls = []
    _FakeTavilyClient.response = {"results": [
        {"title": "A", "content": "x " * 400, "url": "https://a"},
        {"title": "A", "content": "dup", "url": "https://a"},
        {"title": "B", "content": "b", "url": "https://b"}]}
    out = tools._tavily("q", 3)
    assert [r.split(" — ")[0] for r in out] == ["A", "B"]          # deduped by url
    assert len(out[0]) < config.SEARCH_SNIPPET_CHARS + 40            # snippet capped
    call = _FakeTavilyClient.calls[0]
    assert call["search_depth"] == "basic" and call["max_results"] == 3
    assert call["timeout"] == config.TAVILY_TIMEOUT_SECONDS


def test_tavily_without_key_returns_empty(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    assert tools._tavily("q", 3) == []


def test_falls_back_to_ddgs_auto_when_tavily_fails(monkeypatch):
    seen = []

    class D:
        def __init__(self, **_):
            pass

        def text(self, query, max_results=3, backend="x", **_):
            seen.append(backend)
            return [{"title": "OK", "body": backend, "href": "https://ok"}]

    _install_ddgs(monkeypatch, D)   # conftest's Tavily client refuses to search
    results, backend = tools.web_search_detailed("q")
    assert results == ["OK — auto (https://ok)"] and backend == "ddgs:auto" and seen == ["auto"]


class _CountingDDGS:
    calls = 0

    def __init__(self, results):
        self._results = results

    def __call__(self, **_):
        _CountingDDGS.calls += 1
        return _FakeDDGS(results=self._results)


def test_search_cache_hit_skips_network(monkeypatch):
    _CountingDDGS.calls = 0
    rows = [{"title": "T", "body": "B", "href": "https://x"}]
    _install_ddgs(monkeypatch, _CountingDDGS(rows))
    first = web_search("spacex news")
    second, backend = tools.web_search_detailed("spacex news")
    assert first == second == ["T — B (https://x)"]
    assert _CountingDDGS.calls == 1 and backend == "cache:ddgs:auto"


def test_search_empty_is_not_cached(monkeypatch):
    _CountingDDGS.calls = 0
    _install_ddgs(monkeypatch, _CountingDDGS([]))
    assert web_search("q") == [] and web_search("q") == []
    assert _CountingDDGS.calls == 2  # ddgs fallback tried again: nothing was cached


def test_search_no_cache_env(monkeypatch):
    monkeypatch.setenv("NEUROROUTE_NO_CACHE", "1")
    _CountingDDGS.calls = 0
    _install_ddgs(monkeypatch, _CountingDDGS([{"title": "T", "body": "B", "href": "h"}]))
    web_search("q")
    web_search("q")
    assert _CountingDDGS.calls == 2


def test_custom_backend_order(monkeypatch):
    seen = []

    class D:
        def __init__(self, **_):
            pass

        def text(self, query, max_results=3, backend="x", **_):
            seen.append(backend)
            return [{"title": "B", "body": "b", "href": "h"}]

    _install_ddgs(monkeypatch, D)
    results, backend = tools.web_search_detailed("q", backends=("ddgs:auto", "tavily"))
    assert backend == "ddgs:auto" and seen == ["auto"]


def test_search_total_wait_is_capped(monkeypatch):
    import time as _time

    def slow(query, n):
        _time.sleep(1.0)
        return ["late"]

    monkeypatch.setattr(tools, "_tavily", slow)

    class SlowD:
        def __init__(self, **_):
            pass

        def text(self, *a, **k):
            _time.sleep(1.0)
            return [{"title": "late", "body": "x", "href": "h"}]

    monkeypatch.setattr(config, "SEARCH_TOTAL_TIMEOUT_SECONDS", 0.3)
    _install_ddgs(monkeypatch, SlowD)
    start = _time.perf_counter()
    assert web_search("q") == []
    assert _time.perf_counter() - start < 0.6


def test_search_config():
    assert config.SEARCH_TOTAL_TIMEOUT_SECONDS == 4.0
    assert config.SEARCH_BACKENDS == ("tavily", "ddgs:auto")


def test_search_drops_duplicates(monkeypatch):
    rows = [{"title": "A", "body": "a", "href": "https://x/a"}] * 2 + [
        {"title": "B", "body": "b", "href": "https://x/b"}, {"title": "C", "body": "c", "href": "https://x/c"}]
    _install_ddgs(monkeypatch, lambda **k: _FakeDDGS(results=rows))
    assert [r[0] for r in web_search("q", n=3)] == ["A", "B", "C"]


def test_search_formats_top_n(monkeypatch):
    rows = [{"title": f"T{i}", "body": f"B{i}", "href": f"https://x/{i}"} for i in range(5)]
    _install_ddgs(monkeypatch, lambda **k: _FakeDDGS(results=rows))
    assert web_search("q", n=3) == ["T0 — B0 (https://x/0)", "T1 — B1 (https://x/1)", "T2 — B2 (https://x/2)"]


# --- Retrieval ----------------------------------------------------------------

def test_chunk_markdown_prefixes_title_and_caps_size():
    text = "# Refund Policy\n\n" + "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(4))
    chunks = retrieval.chunk_markdown(text, max_chars=400)
    assert len(chunks) >= 4
    assert all(c.startswith("[Refund Policy] ") for c in chunks)
    assert all(len(c) <= 400 + len("[Refund Policy] ") for c in chunks)


@pytest.fixture(scope="module")
def kb_index(tmp_path_factory):
    """Index the real data/kb once into a temp chroma dir (local embeddings, no API)."""
    path = tmp_path_factory.mktemp("chroma")
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "CHROMA_DIR", path)
    mp.setattr(retrieval, "_clients", {})
    retrieval.build_index("data/kb")
    yield path
    mp.undo()


def test_retrieve_refund(kb_index, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", kb_index)
    chunks = retrieval.retrieve("refund window")
    assert len(chunks) == 3
    assert chunks[0].startswith("[NovaPay Refund Policy]")
    assert any("45 days" in c for c in chunks)
    assert "**" not in chunks[0]


def test_retrieve_refund_full_question_ranks_window_first(kb_index, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", kb_index)
    chunks = retrieval.retrieve("How long is the refund window for card payments?")
    assert "45 days" in chunks[0]


@pytest.mark.parametrize("query,title,fact", [
    ("How long does KYC manual review take?", "NovaPay KYC", "2 business days"),
    ("What does the Pro plan cost per month?", "NovaPay Plans", "$79/month"),
    ("When is phone support open on Saturday?", "NovaPay Support Hours", "10:00 am to 4:00 pm"),
])
def test_retrieve_other_docs(kb_index, monkeypatch, query, title, fact):
    monkeypatch.setattr(config, "CHROMA_DIR", kb_index)
    chunks = retrieval.retrieve(query)
    assert any(c.startswith(f"[{title}") and fact in c for c in chunks)


def test_retrieve_failure_returns_empty(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("chroma broke")

    monkeypatch.setattr(retrieval, "_collection", boom)
    monkeypatch.setattr(retrieval, "build_index", boom)
    assert retrieval.retrieve("refund window") == []


def test_kb_has_6_to_8_docs():
    docs = sorted(config.KB_DIR.glob("*.md"))
    assert 6 <= len(docs) <= 8


# --- Vision -------------------------------------------------------------------

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def test_vision_no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(clients, "load_dotenv", lambda *a, **k: None)
    r = vision.describe_image(PNG, "What is the total?")
    assert r.ok is False
    assert r.text.startswith("vision unavailable")


def test_vision_empty_image():
    r = vision.describe_image(b"", "q")
    assert r.ok is False and r.text.startswith("vision unavailable")


def test_vision_api_error_is_unavailable(monkeypatch):
    class Err(Exception):
        code = 404

    def gen(**kwargs):
        raise Err("NOT_FOUND")

    monkeypatch.setattr(clients, "_get_gemini_client",
                        lambda: SimpleNamespace(models=SimpleNamespace(generate_content=gen)))
    r = vision.describe_image(PNG, "q")
    assert r.ok is False and r.text.startswith("vision unavailable") and "404" in r.error


def test_vision_prompt_includes_query(monkeypatch):
    seen = {}

    def fake(image_bytes, prompt):
        seen["prompt"] = prompt
        return clients.LLMResult("TOTAL $43.84", 1100, 8, 900.0, True, None)

    monkeypatch.setattr(vision, "gemini_vision", fake)
    r = vision.describe_image(PNG, "What is the total on this receipt?")
    assert r.ok and r.text == "TOTAL $43.84"
    assert "What is the total on this receipt?" in seen["prompt"]
    assert "ONLY the information" in seen["prompt"] and "Do not transcribe" in seen["prompt"]
    assert config.VISION == "gemini-3.5-flash-lite"


def test_vision_is_capped_at_150_tokens(monkeypatch):
    fake_kwargs = {}

    class FakeGemini:
        def __init__(self):
            self.models = SimpleNamespace(generate_content=self.gen)

        def gen(self, **kwargs):
            fake_kwargs.update(kwargs)
            return SimpleNamespace(text="ok", usage_metadata=SimpleNamespace(
                prompt_token_count=1, candidates_token_count=1, thoughts_token_count=0))

    monkeypatch.setattr(clients, "_get_gemini_client", lambda: FakeGemini())
    vision.describe_image(PNG, "total?")
    assert config.VISION_MAX_TOKENS == 150
    assert fake_kwargs["config"].max_output_tokens == 150


def test_vision_without_question_uses_general_prompt(monkeypatch):
    seen = {}
    monkeypatch.setattr(vision, "gemini_vision",
                        lambda img, prompt: seen.update(p=prompt) or clients.LLMResult("x", 1, 1, 1.0, True))
    vision.describe_image(PNG, "  ")
    assert "without a question" in seen["p"]


# --- Test images --------------------------------------------------------------

def test_test_images_exist_and_receipt_math_adds_up():
    import json
    from decimal import Decimal

    images = config.ROOT / "benchmark" / "images"
    assert (images / "receipt.jpg").stat().st_size > 10_000
    assert (images / "bar_chart.png").stat().st_size > 5_000
    receipt = json.loads((images / "expected.json").read_text())[0]
    subtotal = sum(Decimal(v) for v in receipt["items"].values())
    assert f"{subtotal:.2f}" == receipt["subtotal"]
    assert Decimal(receipt["subtotal"]) + Decimal(receipt["tax"]) == Decimal(receipt["total"])
