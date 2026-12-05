"""T0 model timing test: gpt-oss-20b (low reasoning) vs qwen3.8-27b (thinking off).

10 easy questions with the real T0 answer prompt, cache off, 1 warm-up call per model,
models interleaved per question. Prints median latency and cost per call, and the
baseline's cost per easy call (from the Phase 5 live run) as the cost ceiling.
Run: python scripts/t0_timing.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

os.environ["NEUROROUTE_NO_CACHE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute import config  # noqa: E402
from neuroroute.clients import groq_chat  # noqa: E402
from neuroroute.confidence import split_answer  # noqa: E402
from neuroroute.executor import build_answer_messages  # noqa: E402
from neuroroute.graph import Tier  # noqa: E402
from neuroroute.trace import cost_of  # noqa: E402

QUESTIONS = [
    "What is the capital of Japan?",
    "Who wrote Pride and Prejudice?",
    "How many continents are there?",
    "What is the chemical symbol for gold?",
    "Which planet is known as the Red Planet?",
    "What is the largest ocean on Earth?",
    "Who painted the Mona Lisa?",
    "What is the boiling point of water in Celsius at sea level?",
    "How many sides does a hexagon have?",
    "What language is mainly spoken in Brazil?",
]
CANDIDATES = {
    "gpt-oss-20b (low)": (config.SMALL, "low"),
    "qwen3.8-27b (no think)": (config.VERIFIER, None),  # MODEL_PARAMS: reasoning_effort none
}


def call(model: str, effort: str | None, q: str):
    return groq_chat(model, build_answer_messages(q, Tier.T0_FAST, {}), max_tokens=256, reasoning_effort=effort)


def main() -> None:
    for name, (model, effort) in CANDIDATES.items():
        w = call(model, effort, "What is 2 + 2?")
        print(f"warm-up {name}: {w.ms:.0f} ms ok={w.ok}")

    results = {name: [] for name in CANDIDATES}
    for q in QUESTIONS:
        for name, (model, effort) in CANDIDATES.items():
            r = call(model, effort, q)
            results[name].append((q, r))

    phase5 = json.loads((config.ROOT / "benchmark" / "results" / "phase5_compare.json").read_text())
    baseline_easy = next(row["fixed"]["total_cost"] for row in phase5 if row["label"] == "trivial")

    print(f"\n{'model':<24}{'median ms':>10}{'p90 ms':>8}{'tok in':>8}{'tok out':>8}{'median $/call':>15}{'ok':>6}")
    summary = {}
    for name, rows in results.items():
        model = CANDIDATES[name][0]
        ok = [r for _, r in rows if r.ok]
        ms = sorted(r.ms for r in ok)
        costs = [cost_of(model, r.tokens_in, r.tokens_out) for r in ok]
        summary[name] = (statistics.median(ms), statistics.median(costs))
        print(f"{name:<24}{statistics.median(ms):>10.0f}{ms[int(0.9 * (len(ms) - 1))]:>8.0f}"
              f"{statistics.median(r.tokens_in for r in ok):>8.0f}{statistics.median(r.tokens_out for r in ok):>8.0f}"
              f"{statistics.median(costs):>15.6f}{len(ok):>4}/{len(rows)}")
    print(f"{'baseline (easy call)':<24}{'':>10}{'':>8}{'':>8}{'':>8}{baseline_easy:>15.6f}")

    eligible = {n: v for n, v in summary.items() if v[1] < baseline_easy}
    winner = min(eligible, key=lambda n: eligible[n][0]) if eligible else None
    print(f"\nwinner (lowest median latency with cost < baseline): {winner}")

    print("\nanswers:")
    for i, q in enumerate(QUESTIONS):
        line = " | ".join(f"{n.split()[0]}: {split_answer(results[n][i][1].text)[0][:45]!r}" for n in CANDIDATES)
        print(f"  {q[:40]:<40} {line}")


if __name__ == "__main__":
    main()
