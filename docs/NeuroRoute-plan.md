# NeuroRoute Implementation Plan

> Built phase by phase with Claude Code. Before each phase: do the **Setup** block, then we write that phase's Claude Code prompt together based on how the previous phase went. Each phase ends with a **Check** that must pass before moving on.

**Goal:** An adaptive inference system that builds a different compute pathway per query and proves it beats a fixed pipeline on cost and latency without losing accuracy.

**Architecture:** Hybrid estimator (rules → SMALL judge only when unsure) produces scores; a graph generator turns them into a tiered node list; an executor runs it while a Trace records tokens/ms/cost per node; a confidence check escalates one tier at a time (max 2). A benchmark compares against a fixed "LARGE (medium reasoning) + RAG" pipeline; Streamlit shows both.

**Tech Stack:** Python 3.11, `groq`, `google-genai`, `chromadb`, `ddgs` (DuckDuckGo), `streamlit`, `pandas`, `plotly`, `python-dotenv`, `pytest`.

**Spec:** `NeuroRoute-design.md`

**Timeline:** start ~1:00 pm → done ~7:30 pm (30 min buffer).

## Global Constraints
- No Docker, Redis, DB, auth, deployment, self-hosted models, React, or audio.
- All model IDs, prices, thresholds live only in `neuroroute/config.py`.
- Keys only in `.env` (never committed).
- No routing hardcoded per demo query; routing comes only from estimator output.
- Benchmark results are saved to disk; the demo never runs the benchmark live.
- Unit tests never call real APIs (clients are mocked); live checks are separate scripts.
- API-only (no local LLMs). Free-tier protection is mandatory:
  - Disk response cache (`cache/` folder, key = hash of model + messages + params). Same call twice → second is free. Non-empty web search results are cached the same way (empty ones are not). `NEUROROUTE_NO_CACHE=1` disables it for live latency demos.
  - Client-side rate limiter per model (default 20 requests/min, below Groq's free limit) — waits instead of hitting 429.
  - Usage counter: every real API call logged to `usage.jsonl` (model, tokens, time); `python scripts/usage_today.py` prints today's calls/tokens per model.
  - Token caps: answer max_tokens per tier budget; retrieval k=3 chunks of ~400 chars; judge max_tokens 300 (SMALL, low reasoning — hidden reasoning counts toward the cap).
  - Dev and smoke checks use SMALL only unless the phase needs a bigger model.
  - Benchmark runs once (resumable); threshold tuning re-uses cached answers.
  - If a model's daily quota is exhausted, `FALLBACK` map in config swaps to another Groq model and the Trace notes it.

## Review Focus
1. Groq 429 rate-limit → retry with exponential backoff (3 tries), then record the node as failed instead of crashing. (Test in Phase 1.)
2. Judge/self-rating returns malformed JSON → fall back to safe defaults (tier T1, confidence 0.5). (Tests in Phases 2 and 5.)
3. Image uploaded with empty/very short text → still routes through vision node. (Test in Phase 4.)
4. Web search fails or returns nothing → answer continues without tool output, Trace notes `tool_failed`. (Test in Phase 3.)
5. Gemini key missing → vision node returns a clear "vision unavailable" note, text path still works. (Test in Phase 3.)

---

## File Map
```
neuroroute/
  config.py          models, prices, thresholds, tier budgets
  clients.py         Groq + Gemini wrappers with timing + retry
  trace.py           NodeRecord, Trace, cost calc
  estimator.py       rules + judge cascade
  graph.py           Tier, Node, build_graph
  components/
    retrieval.py     KB indexing + retrieve
    tools.py         calculator, web_search
    vision.py        describe_image
  executor.py        runs a graph
  confidence.py      self-rating + checks + verifier
  router.py          run(): estimate → graph → execute → confidence → escalate
  baseline.py        run_fixed(): always LARGE (medium reasoning) + RAG
data/kb/             6–8 fictional company docs (markdown)
benchmark/
  dataset.jsonl, images/, grader.py, run_benchmark.py, results/
app/
  Home.py            Ask page
  pages/2_Benchmark.py
scripts/smoke_*.py   live API checks
tests/
```

## Shared Interfaces (the names every phase uses)
- `LLMResult(text: str, tokens_in: int, tokens_out: int, ms: float, ok: bool, error: str|None)`
- `groq_chat(model: str, messages: list[dict], max_tokens: int = 512, json_mode: bool = False, temperature: float = 0.2, reasoning_effort: str|None = None) -> LLMResult` (reasoning_effort overrides the model default; tiers pass their budget's effort)
- `gemini_vision(image_bytes: bytes, prompt: str) -> LLMResult`
- `NodeRecord(name: str, kind: str, model: str|None, tokens_in: int, tokens_out: int, ms: float, cost_usd: float, note: str = "")`
- `Trace(query, has_image, estimate: Estimate|None, tiers_tried: list[str], nodes: list[NodeRecord], confidence: float, escalations: int, answer: str)` with properties `total_ms`, `total_cost`, `judge_ran` (estimator called the LLM judge — for the judge call rate), and `to_dict()`. The estimator always adds an `estimator_rules` node (note says why the judge was skipped or called) and an `estimator_judge` node only when it ran.
- `cost_of(model: str, tokens_in: int, tokens_out: int) -> float`
- `Estimate(complexity: float, risk: float, needs_retrieval: bool, needs_tool: Literal["none","calc","search"], needs_vision: bool, source: Literal["rules","judge"])`
- `Tier = Enum("T0_FAST","T1_STANDARD","T2_CRITICAL")`; `Node(kind: Literal["vision","retrieval","tool","answer","verify"], model: str|None, params: dict)`; `Graph(tier: Tier, nodes: list[Node], budget: dict)`
- `run(query: str, image: bytes|None = None, strictness: float = 0.0) -> Trace` (strictness raises every confidence threshold, capped at 0.99); `run_fixed(query: str, image: bytes|None = None) -> Trace`; `router.warm_up()` loads the embedding model + index once at startup
- `execute(graph, query, image, trace, ctx: dict|None = None) -> str` — pass the same ctx on escalation and vision/retrieval/tool results are reused (recorded as "reused from <tier>"); `Trace.stop_reason` says why the router stopped

## Config values (Phase 1, tune in Phase 6)
- Models (confirmed from the user's Groq console, 2026-12-05 — Llama 8B/70B are NOT available; reordered by price after Phase 1, qwen is the most expensive per token): `SMALL=openai/gpt-oss-20b` (reasoning_effort="low"), `LARGE=openai/gpt-oss-120b` (reasoning_effort from the tier budget), `VERIFIER=qwen/qwen3.8-27b` (thinking off: reasoning_effort="none", reasoning_format="hidden"; T2 only), `VISION=gemini-3.5-flash-lite` (thinking_level="minimal"; gemini-2.5-flash is closed to new users). `GRADER=VERIFIER` (qwen, a different family from the gpt-oss answerers). Everywhere this plan says "8B" read SMALL, "70B" read LARGE, "120B verifier" read VERIFIER.
- Prices (USD per 1M in/out): SMALL 0.17/0.36, LARGE 0.33/0.71, VERIFIER 0.80/4.00, VISION 0.30/2.50.
- Groq free limits (each model): 30 req/min, 1K req/day, **8K tokens/min**, 200K tokens/day. Limiter must be token-aware: ≤25 req/min AND ≤7,000 tokens/min per model (estimate tokens before the call, correct after). Tokens/min is the real bottleneck for RAG calls.
- Prices (USD per 1M tokens in/out, "equivalent cost"): confirm from groq.com/pricing and Gemini pricing page during Setup
- Rules "confidently easy": complexity < 0.25 AND risk < 0.2 AND no retrieval/tool/vision flags → skip judge
- Tier mapping (retuned after Phase 5, again after the first benchmark): risk ≥ 0.6 → T2 (risk only); a clean calculator expression (and nothing else needed, complexity < 0.6) → T0, where the small model only phrases the number; a low-complexity (< 0.3) KB question with no tool → T0 + retrieval; otherwise complexity ≥ 0.3 or needs_retrieval or needs_tool → T1; else T0.
- Escalation by cause: if the confidence was set by missing evidence (weak retrieval, failed search), escalate the EVIDENCE once — widen retrieval to 8 chunks or retry search with the backup source first — rerun the answer at the same tier, then stop (stop reason `missing_evidence` if still missing). No T2 repair pass for missing evidence. Truncation, hedging, low self-rating, "I don't know" and verifier rejections move up a tier. `Trace.escalation_types` records "evidence" / "tier" per escalation; the summary reports `escalations_by_type`.
- Search: Tavily (basic depth, 3 s timeout) primary, ddgs "auto" fallback, all inside the 4 s cap and the search cache. Gemini Google Search grounding was rejected (not on the free tier).
- Risk rules: medical / legal / finance families of STRONG terms (one hit = high risk) and DOMAIN terms that are high risk only with a personal/decision cue ("should I", "can I", "is it safe/legal", "my ..."); domain term alone → judge.
- Confidence threshold 0.7 (T0/T1), verifier threshold 0.75 (T2); max escalations 2; `strictness` adds to both (cap 0.99)
- Evidence-based confidence (replaces calibration — self-ratings were 0.97–1.00 on everything): final = the LOWEST of the self-rating (T2: VERIFIER score) and every signal that fired: weak retrieval 0.5 (key-term coverage < 0.6 or best similarity < 0.35), search failed 0.5, truncated at max_tokens 0.4, hedging ("I'm not sure", "I cannot verify", "it depends") 0.6, "I don't know" 0.3, empty 0. `Trace.confidence_source` names the signal that set it, `Trace.confidence_signals` lists all.
- Budgets (answer model / reasoning effort / max_tokens): T0 (model from the T0 timing test) low 256; T1 LARGE low 512, or medium 1024 when complexity ≥ 0.6; T2 LARGE medium 2048 + VERIFIER, with high reasoning only in the one repair pass
- Fixed baseline: LARGE with reasoning_effort="medium", max_tokens 512, + retrieval

---

## Phase 0 — Setup (15 min, 1:00–1:15)
**Setup (you do this):**
- [ ] Check Python: `python3 --version` (need 3.11+; if not, `brew install python@3.11`)
- [ ] Check Claude Code runs: `claude --version`
- [ ] `mkdir NeuroRoute && cd NeuroRoute && git init && python3 -m venv .venv && source .venv/bin/activate`
- [ ] Groq key: console.groq.com → sign in → API Keys → Create. Note the exact model IDs listed under Models.
- [ ] Gemini key: aistudio.google.com → Get API key → Create.
- [ ] Create `.env` with `GROQ_API_KEY=...` and `GEMINI_API_KEY=...`; create `.gitignore` with `.venv/`, `.env`, `__pycache__/`, `chroma_db/`
- [ ] Copy `NeuroRoute-design.md` and this plan into `docs/` (Claude Code reads them)

**Check:** `.env` has both keys; `git status` does not show `.env`.

## Phase 1 — Foundation (40 min, 1:15–1:55)
**Setup:** `pip install groq google-genai python-dotenv pytest` then `pip freeze > requirements.txt`. No other services.

**Before building:** open console.groq.com → Settings → Limits and note the free limits (requests/min, requests/day, tokens/day) for the 3 Groq models; same for Gemini in AI Studio. Put them in `config.py` comments and set the limiter just under them.

**Build:** `config.py`, `clients.py` (with cache + rate limiter + usage log), `trace.py`, `scripts/smoke_clients.py`, `scripts/usage_today.py`.
- `groq_chat` / `gemini_vision` time the call with `time.perf_counter`, read token usage from the response, retry 429 with backoff 1s/2s/4s, return `ok=False` on final failure (never raise).
- `cost_of` uses the price table; unknown model → 0.0.

**Tests (`tests/test_trace.py`, `tests/test_clients.py`):**
- `test_cost_of_known_model`: 1,000,000 in + 0 out on SMALL == SMALL input price
- `test_trace_totals`: two NodeRecords (100 ms, $0.01) + (50 ms, $0.02) → `total_ms == 150`, `total_cost == 0.03`
- `test_groq_retry_then_fail`: mocked client raises 429 three times → `LLMResult.ok is False`, no exception
- `test_cache_hit_skips_api`: same call twice → mocked API called once, second result identical
- `test_rate_limiter_waits`: limit 2/min, 3 calls → third call waits (patched clock), no 429

**Check:** `pytest -q` passes; `python scripts/smoke_clients.py` prints a reply + ms + tokens from SMALL, LARGE (each tier effort), VERIFIER and Gemini (on a sample image).

## Phase 2 — Complexity Estimator (45 min, 1:55–2:40)
**Setup:** none.

**Build:** `estimator.py`
- `rule_features(query: str, has_image: bool) -> Estimate` — signals: word count, math chars/digits, risk keywords (diagnosis, dosage, lawsuit, invest, tax, contract…), recency words (latest, today, current, news, price of), KB words (company/policy terms from data/kb), multi-step words (compare, explain why, step by step, prove).
- `estimate(query: str, has_image: bool, trace: Trace) -> Estimate` — if rules are "confidently easy" return with `source="rules"` (no API call); else call SMALL with `json_mode=True` asking for the Estimate fields, merge with rule flags (OR the booleans, max the risk), `source="judge"`, and add the judge call as a NodeRecord kind `"estimator"`.

**Tests (`tests/test_estimator.py`, judge mocked):**
- `test_trivial_query_skips_judge`: "What is the capital of France?" → `source=="rules"`, judge mock not called
- `test_math_flags_calc`: "What is 17% of 2340?" → `needs_tool=="calc"`
- `test_recency_flags_search`: "latest news on SpaceX launch" → `needs_tool=="search"`
- `test_medical_high_risk`: "What dosage of ibuprofen is safe with warfarin?" → `risk >= 0.6`
- `test_image_sets_vision`: any text, has_image=True → `needs_vision is True`
- `test_judge_bad_json_falls_back`: mock returns "not json" → complexity 0.5, risk 0.3, no crash

**Check:** `pytest -q` passes; a tiny script printing estimates for 10 varied queries looks sensible to you.

## Phase 3 — Components (50 min, 2:40–3:30)
**Setup:**
- [ ] `pip install chromadb ddgs` (Chroma downloads a ~80 MB embedding model on first run — be on Wi-Fi)
- [ ] Put 1–2 test images in `benchmark/images/` (receipt, chart, or a product photo)

**Build:**
- `data/kb/`: 6–8 short markdown docs for a fictional company "NovaPay" (refund policy, fees, KYC rules, outage SLAs, support hours, product tiers) with specific made-up numbers so answers are checkable.
- `retrieval.py`: `build_index(kb_dir="data/kb") -> None` (chunk ~500 chars, persist to `chroma_db/`), `retrieve(query: str, k: int = 3) -> list[str]`.
- `tools.py`: `calculator(expr: str) -> str` (safe AST eval, no `eval`), `web_search(query: str, n: int = 3) -> list[str]` (returns [] on error).
- `vision.py`: `describe_image(image_bytes: bytes, query: str) -> LLMResult` (missing key → `ok=False`, text "vision unavailable").

**Tests (`tests/test_components.py`):**
- `test_calculator`: `"0.17*2340"` → `"397.8"`; `"__import__('os')"` → error string, no execution
- `test_retrieve_refund`: after build_index, `retrieve("refund window")` top chunk contains the refund-policy text
- `test_search_failure_returns_empty`: mocked DDGS raises → `[]`
- `test_vision_no_key`: env without GEMINI_API_KEY → `ok is False`

**Check:** `pytest -q` passes; live: one web search prints 3 snippets, one image prints a description.

## Phase 4 — Graph Generator + Executor (45 min, 3:30–4:15)
**Setup:** none.

**Build:**
- `graph.py`: `choose_tier(e: Estimate) -> Tier` (mapping from Config values); `build_graph(e: Estimate, tier: Tier | None = None) -> Graph` — node order: [vision if needs_vision] → [retrieval if needs_retrieval] → [tool if needs_tool≠none] → answer (T0 low, T1 LARGE low/medium by complexity, T2 LARGE medium — model and effort from the tier budget) → [verify with VERIFIER if T2]. Budget from config.
- `executor.py`: `execute(graph: Graph, query: str, image: bytes|None, trace: Trace) -> str` — runs nodes in order, passes context (image description, retrieved chunks, tool output) into the answer prompt, appends a NodeRecord per node, failed tool/vision nodes add a note and continue.

**Tests (`tests/test_graph.py`, `tests/test_executor.py`, clients mocked):**
- `test_easy_is_t0_single_node`: low scores → `[answer(SMALL)]`
- `test_kb_query_t1_with_retrieval`: needs_retrieval → `[retrieval, answer(LARGE)]`
- `test_high_risk_t2_has_verify`: risk 0.8 → last node is `verify(VERIFIER)`
- `test_image_only_query_routes_vision`: query "" + image → first node `vision`
- `test_executor_records_every_node`: 3-node graph → 3 NodeRecords in trace

**Check:** `pytest -q` passes; a script prints the graph for 6 query types — each different.

## Phase 5 — Confidence + Escalation + Router (40 min, 4:15–4:55)
**Setup:** none.

**Build:**
- `confidence.py`: `self_confidence(answer: str, rating_json: str) -> float` (answer prompt asks the model to end with JSON `{"confidence": 0-1}`; strip it from the shown answer); penalties: empty → 0, contains "I don't know"/"I cannot" → min(score, 0.3). `evidence_confidence(answer, rating_json, ctx, verifier_score=None) -> (score, source, signals)` takes the lowest signal (see Config values). `verify(query, answer, context, trace) -> float` calls VERIFIER, returns its 0–1 score.
- `router.py`: `run(query, image=None) -> Trace` — estimate → tier → build → execute → confidence; if below threshold and escalations < 2 → next tier, rebuild (keep flags), re-execute; record `tiers_tried`, `escalations`; stop at confidence ≥ threshold or budget hit.
- `baseline.py`: `run_fixed(query, image=None) -> Trace` — always vision(if image) + retrieval + LARGE (reasoning_effort="medium", from `config.BASELINE`), no estimator, no escalation.

**Tests (`tests/test_router.py`, mocked):**
- `test_confident_t0_stops`: confidence 0.9 → `escalations == 0`, `tiers_tried == ["T0_FAST"]`
- `test_low_confidence_escalates`: confidences 0.4 then 0.85 → `tiers_tried == ["T0_FAST","T1_STANDARD"]`
- `test_escalation_capped_at_two`: always 0.2 → `escalations == 2`, returns last answer
- `test_bad_rating_json_defaults_half`: unparsable rating → confidence 0.5 → escalates

**Check:** `pytest -q` passes; `python -c "from neuroroute.router import run; print(run('What is 2+2?').to_dict())"` shows T0, ~100–300 ms; a medical query shows T2 with a verify node.

## Phase 6 — Benchmark (60 min, 4:55–5:55)
**Setup:**
- [ ] Add 4 more images to `benchmark/images/` (5 total)
- [ ] Expect the full run to take 15–30 min because of rate limits — start it, then move to Phase 7 while it runs
- [ ] Before starting: `python scripts/usage_today.py` — make sure today's LARGE (gpt-oss-120b) and VERIFIER (qwen, also the grader) usage leaves room (estimate: ~250–300 calls total; LARGE is the heaviest: answers and baseline). Do a 5-row dry run first (`--limit 5`).

**Build:**
- `benchmark/dataset.jsonl`: 50 rows `{id, category, query, image?, reference}` — 12 easy factual, 8 math, 10 NovaPay KB, 6 current events, 9 high-risk, 5 image.
- `grader.py`: `grade(query, reference, answer) -> bool` using GRADER (VERIFIER, qwen/qwen3.8-27b — a different model family from the gpt-oss answerers) with a strict yes/no JSON verdict (current-events rows: graded "reasonable/up-to-date", not exact).
- `run_benchmark.py`: runs `run` and `run_fixed` on every row, 1 s sleep between calls, writes `results/results.jsonl` (both traces + grades) and `results/summary.json`: per system → accuracy, avg_ms, p95_ms, total_cost, tier distribution, escalations; resumes from existing results if interrupted.

**Tests:** `test_summary_math` — 3 fake rows → correct accuracy/avg/p95.

**Check:** summary.json exists; NeuroRoute shows lower avg latency and cost than Fixed with accuracy within ~5 points. If not, tune thresholds in config and re-run only NeuroRoute.

## Phase 7 — Streamlit UI (60 min, 5:30–6:30, overlaps benchmark run)
**Setup:** `pip install streamlit pandas plotly` (graph diagram uses `st.graphviz_chart` — no system Graphviz install needed).

**Build:**
- `app/Home.py` (Ask): text box + image uploader + 5 one-click demo queries (easy, math, NovaPay, high-risk, image). Shows: estimator scores + source (rules/judge), the pipeline as a left-to-right diagram (node colour by kind, label with model + ms), per-node table (model, tokens, ms, $), confidence bar, escalation path ("T0 → T1"), answer, and "vs fixed pipeline" estimated savings.
- `app/pages/2_Benchmark.py`: reads `results/summary.json` + `results.jsonl`; KPI tiles (cost saved %, latency saved %, accuracy both), bar chart cost & latency by system, accuracy by category, pie of tier distribution, table of escalated queries.

**Check:** `streamlit run app/Home.py` — all 5 demo queries work, each shows a different pipeline; Benchmark page loads charts.

## Phase 8 — Polish + Final Check (30 min, 6:30–7:00)
**Setup:** none.

**Build:** README (problem, architecture diagram in text, how to run, results table copied from summary.json), fix anything flaky, freeze `requirements.txt`, commit.

**Check (end-to-end):** fresh terminal → `source .venv/bin/activate && pytest -q && streamlit run app/Home.py` → run all 5 demo queries + open Benchmark page with no errors. Screenshot the best pipelines and charts for the PPT.

---

## Spec coverage
Which model → graph/answer node · Retrieval → Phase 3/4 · Vision → Phase 3/4 · Tool → Phase 3/4 · Verify → T2 verify node · Budget → tier budgets · When to stop → Phase 5 · 3+ components → 3 Groq + Gemini + RAG + 2 tools · Confidence → Phase 5 · Cost/latency tracking → Trace (Phase 1) · Escalation → Phase 5 · Measurable improvement → Phase 6/7.
