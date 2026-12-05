# NeuroRoute — Design (2026-12-05)

## Why
Hackathon problem SNH-AI-02. Goal: win. Build must be done by 8 pm today (PPT + demo video come after), so everything favours fast setup, a clear on-screen demo, and hard numbers proving it beats a fixed pipeline.

## Goals
- Per request, the system decides: which model, retrieval or not, vision or not, tool or not, verify or not, compute budget, when to stop.
- Pipeline: Input → Complexity Estimator → Graph Generation → Execution → Confidence Check → Escalate / Stop.
- 3+ components, dynamic routing, confidence estimation, cost + latency tracking, automatic escalation.
- Measurable win over a fixed "always big model" pipeline (cost, latency, accuracy).

## Non-goals
- No Docker, Redis, databases, auth, deployment, or self-hosted models.
- No React frontend. No audio path (vision only).

## Anti-goals (fails even if it "works")
- Routing that is secretly hardcoded per demo query.
- A benchmark with no accuracy column (cheap-but-wrong would look like a win).
- Demo breaking live because of rate limits — results must be cached.

## Constraints
- Python 3.11+, MacBook Air M1. Free tiers: Groq + Gemini (keys created during setup).
- Groq rate limits → benchmark retries with backoff, saves results to disk, never re-runs live in the demo.

## Approaches considered (estimator)
- A. Rules only: free, ~1 ms, brittle on short-but-hard queries.
- B. Small LLM judge on every query: smarter, but ~150 ms + tokens even for trivial queries.
- **C. Hybrid cascade — CHOSEN by user.** Rules first; if confidently easy → skip the judge. Otherwise the SMALL judge (gpt-oss-20b) returns JSON. The estimator itself spends compute adaptively.

## Components
| Component | Provider | Role |
|---|---|---|
| Small model (SMALL) | Groq `openai/gpt-oss-20b` (low reasoning) | T0 answers + estimator judge |
| Large model (LARGE) | Groq `openai/gpt-oss-120b` (reasoning effort from tier budget: T1 low, T2 high) | T1/T2 answers, fixed baseline (medium) |
| Verifier (VERIFIER) | Groq `qwen/qwen3.8-27b` (thinking off) | T2 verification + benchmark grader (different family from the gpt-oss answerers) — the most expensive model per token, so used least |
| Vision node (VISION) | Gemini `gemini-3.5-flash-lite` (thinking minimal) | describe/extract from uploaded image |
| Retrieval | ChromaDB local, default embeddings | over a small fictional company knowledge base (so RAG is genuinely needed) |
| Tools | calculator (safe eval), DuckDuckGo web search (no key) | math, current events |
(Model IDs: builder confirms against the provider consoles at setup; keep them in one config file.)

## How it works
1. Estimator → `{complexity 0-1, risk 0-1, needs_retrieval, needs_tool: none|calc|search, needs_vision, source: rules|judge}`. needs_vision = image attached (plain code).
2. Graph generator picks a tier and builds an ordered node list:
   - T0 Fast: one fast model only (low reasoning / thinking off — picked by a timing test).
   - T1 Standard: [retrieval] [tool] → LARGE (low reasoning; medium when complexity ≥ 0.6).
   - T2 Critical (risk ≥ 0.6 only): [retrieval] [tool] → LARGE (medium reasoning) → VERIFIER; one repair pass at high reasoning if verification fails.
   - Vision node is prepended whenever an image is present; its output feeds the text path.
   - Each tier has a budget (answer model, reasoning effort, max tokens, max escalations, latency target).
3. Executor runs nodes, recording model, tokens in/out, ms, cost for each.
4. Confidence (evidence-based): the lowest of the answer's self-rating (in T2 the VERIFIER score instead) and evidence signals — weak retrieval match, failed live search, answer cut off at the token limit, hedging, "I don't know", empty. Self-ratings alone were 0.97–1.00 on everything, so evidence decides. The trace records which signal set the score.
5. Escalation by cause: below threshold because evidence is missing (weak retrieval, failed search) → fetch more evidence (wider retrieval / backup search) and rerun at the same tier once, then stop honestly ("missing_evidence") — a bigger model can't create missing data. Any other cause (truncation, hedging, low self-rating, verifier rejection) → move up one tier. Max 2 escalations; stop when confident or budget spent.
6. Every request returns a Trace: estimator output, graph, per-node metrics, confidence, escalations, total cost/latency, answer.
Cost = tokens × per-million price table in config (free tier, so shown as "equivalent $").

## Benchmark
~50 labelled queries: easy factual, math, knowledge-base (RAG), current events (search), high-risk medical/legal/finance, ~5 with images. Each has a reference answer. Run NeuroRoute vs Fixed baseline (always LARGE gpt-oss-120b, medium reasoning, + RAG). Grade with a VERIFIER (qwen/qwen3.8-27b) judge against reference, so the grader is from a different model family than the answers. Report accuracy, avg/p95 latency, total cost, tier distribution, escalation count. Save to JSON/CSV.

## Demo UI (Streamlit)
- Ask page: text box + optional image → shows estimator scores, the generated graph (diagram), per-node timings/cost, confidence, escalations, answer.
- Benchmark page: loads saved results → NeuroRoute vs Fixed charts + table.

## Left to the builder
File layout, prompts wording, exact thresholds (tune on the benchmark), chart styling.
