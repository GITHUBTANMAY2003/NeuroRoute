"""All model IDs, prices, limits, thresholds and budgets live here and nowhere else."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Models (confirmed against console.groq.com/docs/models, 2026-12-05) ------
# Ordered by price: qwen is the most expensive per token, so it only verifies.
SMALL = "openai/gpt-oss-20b"       # T0 answers + estimator judge
LARGE = "openai/gpt-oss-120b"      # T1/T2 answers (effort from tier budget), baseline
VERIFIER = "qwen/qwen3.8-27b"      # T2 verify node only, thinking off
VISION = "gemini-3.5-flash-lite"   # image description / extraction
# Benchmark judge (Phase 6): a different model family from the gpt-oss answerers.
GRADER = VERIFIER

GROQ_MODELS = (SMALL, LARGE, VERIFIER)

# Extra request params per Groq model so that only the final answer comes back.
# gpt-oss: reasoning_effort low|medium|high; reasoning_format is NOT supported;
#          include_reasoning=False drops message.reasoning from the response.
#          The reasoning_effort here is only the default: callers pass the
#          tier's effort to groq_chat(reasoning_effort=...).
# qwen3.8: reasoning_effort="none" disables thinking; reasoning_format="hidden"
#          returns only the final answer (it also satisfies JSON mode, which
#          rejects "raw"). include_reasoning and reasoning_format are
#          mutually exclusive, so qwen gets only reasoning_format.
MODEL_PARAMS: dict[str, dict] = {
    SMALL: {"reasoning_effort": "low", "include_reasoning": False},
    LARGE: {"reasoning_effort": "medium", "include_reasoning": False},
    VERIFIER: {"reasoning_effort": "none", "reasoning_format": "hidden"},
}

# Gemini 3.5 Flash-Lite has no "off": thinking_level "minimal" is near-off.
VISION_THINKING_LEVEL = "minimal"

# If a model's DAILY quota is exhausted, callers swap to this model and note it
# in the Trace. clients.groq_chat signals it with error "daily_quota_exhausted".
FALLBACK: dict[str, str] = {
    SMALL: LARGE,
    LARGE: VERIFIER,
    VERIFIER: LARGE,
}

# --- Prices (USD per 1M tokens: input, output) — "equivalent cost" -----------
# Groq: console.groq.com/docs/models, read 2026-12-05.
# Gemini 3.5 Flash-Lite: aistudio.google.com/docs/pricing, Standard tier, read
# 2026-12-05 ($0.30 text/image/video/audio in; $2.50 out incl. thinking tokens).
# Free tier for all of these is $0; costs are "equivalent $".
PRICES: dict[str, tuple[float, float]] = {
    SMALL: (0.17, 0.36),
    LARGE: (0.33, 0.71),
    VERIFIER: (0.80, 4.00),
    VISION: (0.30, 2.50),
}

# --- Free-tier limits ---------------------------------------------------------
# Groq free limits (console.groq.com/docs/rate-limits, 2026-12-05), each of the
# three models: 30 req/min, 1K req/day, 8K tokens/min, 200K tokens/day.
# Gemini 3.5 Flash-Lite free limits are only shown in AI Studio
# (aistudio.google.com/rate-limit); kept conservative here.
# The client-side limiter stays just under these so we wait instead of 429.
RATE_LIMITS: dict[str, dict[str, int]] = {
    SMALL: {"rpm": 25, "tpm": 7_000},
    LARGE: {"rpm": 25, "tpm": 7_000},
    VERIFIER: {"rpm": 25, "tpm": 7_000},
    VISION: {"rpm": 8, "tpm": 200_000},
}
DEFAULT_RATE_LIMIT = {"rpm": 20, "tpm": 7_000}

# Retry on 429 / transient errors: 3 attempts with exponential backoff.
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (1, 2, 4)
MAX_RETRY_AFTER_SECONDS = 60
REQUEST_TIMEOUT_SECONDS = 60

# --- Disk cache + usage log ---------------------------------------------------
CACHE_DIR = ROOT / "cache"
USAGE_LOG = ROOT / "usage.jsonl"


def cache_enabled() -> bool:
    """`NEUROROUTE_NO_CACHE=1` disables the disk cache (live latency demos)."""
    return os.getenv("NEUROROUTE_NO_CACHE", "") not in ("1", "true", "yes")


# --- Token caps ---------------------------------------------------------------
# Estimator judge = SMALL, low reasoning, JSON mode. Hidden reasoning counts
# toward max_tokens, so ~300 leaves room for the JSON itself.
JUDGE_MAX_TOKENS = 300
JUDGE_REASONING_EFFORT = "low"
# Focused vision: Gemini extracts only what the question needs (not a full transcript).
VISION_MAX_TOKENS = 150
RETRIEVAL_K = 3
RETRIEVAL_CHUNK_CHARS = 400

# --- Components (Phase 3) -----------------------------------------------------
KB_DIR = ROOT / "data" / "kb"
CHROMA_DIR = ROOT / "chroma_db"
KB_COLLECTION = "novapay_kb"
SEARCH_RESULTS = 3
# One try per backend, in order, all inside SEARCH_TOTAL_TIMEOUT_SECONDS.
# Primary: Tavily (TAVILY_API_KEY), basic depth — live test 2026-12-05: 1.5-1.9 s,
# 3 results. Fallback: ddgs "auto" (races several engines; 3/3 ok in 3.1-3.7 s on
# this network, while ddgs duckduckgo/brave alone failed). Gemini Google Search
# grounding was rejected: not available on the free tier (429 on our key).
SEARCH_BACKENDS = ("tavily", "ddgs:auto")
SEARCH_TOTAL_TIMEOUT_SECONDS = 4.0
SEARCH_TIMEOUT_SECONDS = 3  # per HTTP request inside ddgs
TAVILY_TIMEOUT_SECONDS = 3
TAVILY_SEARCH_DEPTH = "basic"
SEARCH_SNIPPET_CHARS = 400
# Calculator safety caps (no eval; AST only).
CALC_MAX_EXPR_CHARS = 200
CALC_MAX_EXPONENT = 100
CALC_MAX_ABS_RESULT = 1e100

# --- Routing (Phase 1 values, tune in Phase 6) --------------------------------
# Rules are confident (judge skipped) on a clear signal with no ambiguity, or when
# the query is trivially easy: complexity < 0.25 AND risk < 0.2 AND no flags.
EASY_MAX_COMPLEXITY = 0.25
EASY_MAX_RISK = 0.2
# Above this many words a query counts as long/multi-part -> ambiguous -> judge.
LONG_QUERY_WORDS = 40
# With no signal at all, only queries this short count as trivially easy;
# longer plain questions have "no clear signal" -> judge.
TRIVIAL_MAX_WORDS = 15

# Tier mapping. T2 is for risk only; complex but low-risk questions go to T1.
T2_MIN_RISK = 0.6
T1_MIN_COMPLEXITY = 0.3
# A clean calculator result goes to T0 (small model just phrases the number) unless
# the question is this complex.
T0_CALC_MAX_COMPLEXITY = 0.6

# Confidence / escalation.
CONFIDENCE_THRESHOLD = 0.7   # T0, T1
VERIFIER_THRESHOLD = 0.75    # T2 (VERIFIER score replaces the self-rating)
MAX_ESCALATIONS = 2

# Evidence-based confidence: final = the LOWEST of these signals (self-rating or
# verifier, plus every evidence check that fired); the trace records which one set it.
# Models self-rate 0.97-1.00 on almost everything, so the evidence does the work.
EVIDENCE_SIGNALS = {
    "empty": 0.0,           # no answer text
    "idk": 0.3,             # "I don't know" / "I can't answer"
    "truncated": 0.4,       # answer hit its max_tokens
    "retrieval_weak": 0.5,  # retrieval needed but the best match is weak
    "search_failed": 0.5,   # recency query, live search returned nothing
    "hedging": 0.6,         # "I'm not sure", "I cannot verify", "it depends"
}
IDK_CONFIDENCE_CAP = EVIDENCE_SIGNALS["idk"]
# Retrieval is "weak" if fewer than this share of the question's key terms appear in
# the retrieved chunks, or the best chunk's cosine similarity is below the floor.
RETRIEVAL_MIN_TERM_COVERAGE = 0.6
RETRIEVAL_MIN_SIMILARITY = 0.35

# Escalation by cause. Low confidence because evidence is missing (these signals) is
# not fixed by a bigger model: escalate the EVIDENCE instead — widen retrieval to
# EVIDENCE_RETRIEVAL_K chunks or retry search on the backup source first — rerun the
# answer at the same tier, then stop (stop reason "missing_evidence" if still missing).
# Every other low-confidence cause (truncation, hedging, low self-rating, verifier
# rejection, "I don't know") moves up a tier.
EVIDENCE_CAUSES = ("retrieval_weak", "search_failed")
EVIDENCE_RETRIEVAL_K = 8
# Stop escalating / repairing once the request has spent this long.
LATENCY_BUDGET_MS = 15_000
# run(strictness=...) adds this much to every threshold; thresholds cap at 0.99.
MAX_THRESHOLD = 0.99
VERIFIER_MAX_TOKENS = 200

# Safe defaults when judge / self-rating JSON is malformed.
DEFAULT_COMPLEXITY = 0.5
DEFAULT_RISK = 0.3
DEFAULT_CONFIDENCE = 0.5

# Per tier: answer model, its reasoning effort, answer max_tokens (gpt-oss spends
# part of max_tokens on hidden reasoning), and whether VERIFIER checks the answer.
TIER_BUDGETS: dict[str, dict] = {
    # T0 timing test (scripts/t0_timing.py, 2026-12-05, 10 easy questions, cache off):
    # gpt-oss-20b low: median 517 ms, $0.000048/call; qwen3.8-27b no-think: median 275 ms
    # but $0.000226/call, above the baseline's $0.000205 per easy call -> keep gpt-oss-20b.
    "T0_FAST": {"model": SMALL, "reasoning_effort": "low", "max_tokens": 256, "verify": False},
    # Complex (complexity >= complex_min) but low-risk questions: medium reasoning and
    # more room, so a long multi-part answer isn't cut off.
    "T1_STANDARD": {"model": LARGE, "reasoning_effort": "low", "max_tokens": 512, "verify": False,
                    "complex_min_complexity": 0.6, "complex_reasoning_effort": "medium",
                    "complex_max_tokens": 1024},
    # Medium reasoning + VERIFIER; high reasoning only in the one repair pass.
    # 2048 so high reasoning can't use up the whole budget.
    "T2_CRITICAL": {"model": LARGE, "reasoning_effort": "medium", "max_tokens": 2048, "verify": True,
                    "repair_reasoning_effort": "high"},
}

# Fixed "always big model" pipeline the benchmark compares against.
BASELINE = {"model": LARGE, "reasoning_effort": "medium", "max_tokens": 512, "retrieval": True}
