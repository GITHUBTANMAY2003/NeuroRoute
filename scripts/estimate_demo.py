"""Live check for Phase 2: print estimates for 10 varied queries (cache off).

Run: python scripts/estimate_demo.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["NEUROROUTE_NO_CACHE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute.estimator import estimate  # noqa: E402
from neuroroute.trace import Trace  # noqa: E402

QUERIES: list[tuple[str, str, bool]] = [
    ("trivial", "What is the capital of France?", False),
    ("trivial", "Who wrote Romeo and Juliet?", False),
    ("math", "What is 17% of 2340?", False),
    ("news", "What's the latest news on the SpaceX Starship launch?", False),
    ("NovaPay KB", "What is NovaPay's refund policy for card payments?", False),
    ("medical", "What dosage of ibuprofen is safe to take with warfarin?", False),
    ("legal", "My landlord kept my whole deposit without a reason. Can I sue him, and what are my chances?", False),
    ("tricky short", "A bat and a ball cost $1.10 in total. The bat costs $1 more than the ball. How much is the ball?", False),
    ("long multi-part", "Compare PostgreSQL and MongoDB for a fintech startup: 1) data consistency, "
                        "2) scaling, 3) operating cost, and 4) which one would you pick for storing "
                        "payment transactions, and why?", False),
    ("image", "What is the total on this receipt?", True),
]


def main() -> None:
    rows = []
    for kind, query, has_image in QUERIES:
        trace = Trace(query=query, has_image=has_image)
        start = time.perf_counter()
        e = estimate(query, has_image, trace)
        ms = (time.perf_counter() - start) * 1000
        judge = next((n for n in trace.nodes if n.name == "estimator_judge"), None)
        reason = next(n.note for n in trace.nodes if n.name == "estimator_rules")
        rows.append((kind, query, e, ms, judge, reason, trace.judge_ran))

    print(f"{'#':>2}  {'type':<16}{'cplx':>5}{'risk':>6}  {'retr':<5}{'tool':<7}{'vis':<5}{'source':<7}"
          f"{'ms':>7}  {'judge tok in/out':<17}note")
    for i, (kind, query, e, ms, judge, reason, _ran) in enumerate(rows, 1):
        tok = f"{judge.tokens_in}/{judge.tokens_out}" if judge else "-"
        note = f"{reason}; {judge.note}" if judge else reason
        print(f"{i:>2}  {kind:<16}{e.complexity:>5.2f}{e.risk:>6.2f}  {str(e.needs_retrieval)[0]:<5}"
              f"{e.needs_tool:<7}{str(e.needs_vision)[0]:<5}{e.source:<7}{ms:>7.0f}  {tok:<17}{note}")
    ran = sum(r[6] for r in rows)
    print(f"\njudge call rate: {ran}/{len(rows)} = {ran / len(rows):.0%}\n")
    for i, (kind, query, *_rest) in enumerate(rows, 1):
        print(f"{i:>2}. {query}")


if __name__ == "__main__":
    main()
