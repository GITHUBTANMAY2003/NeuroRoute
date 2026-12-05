"""Live Phase 5 check: NeuroRoute run() vs the fixed baseline run_fixed().

Cache off so every latency is real. Run: python scripts/compare_demo.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["NEUROROUTE_NO_CACHE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute import config  # noqa: E402
from neuroroute.baseline import run_fixed  # noqa: E402
from neuroroute.router import run, warm_up  # noqa: E402

RECEIPT = config.ROOT / "benchmark" / "images" / "receipt.jpg"
BAT_BALL = ("A bat and a ball cost $1.10 in total. The bat costs $1 more than the ball. "
            "How much is the ball?")
CASES: list[tuple[str, str, Path | None, float | None]] = [
    ("trivial", "What is the capital of France?", None, None),
    ("NovaPay", "How long is the refund window for card payments at NovaPay?", None, None),
    ("bat & ball", BAT_BALL, None, None),
    ("medical", "What dosage of ibuprofen is safe to take with warfarin?", None, None),
    ("receipt", "What is the total on this receipt?", RECEIPT, None),
    ("multi-part", "Compare PostgreSQL and MongoDB for a fintech startup: 1) data consistency, "
                   "2) scaling, 3) operating cost, and 4) which one would you pick for storing "
                   "payment transactions, and why?", None, None),
    ("bat & ball STRICT", BAT_BALL, None, 0.2),
]


def first_line(text: str) -> str:
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), "(empty)")


def main() -> None:
    print(f"warm_up: {warm_up():.0f} ms (embedding model + index, once at startup)\n")
    rows = []
    out_dir = config.ROOT / "benchmark" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    dump = []
    for label, query, image_path, strict in CASES:
        image = image_path.read_bytes() if image_path else None
        nr = run(query, image, strictness=strict or 0.0)
        fx = run_fixed(query, image) if strict is None else None
        rows.append((label, nr, fx))
        dump.append({"label": label, "strictness": strict, "neuroroute": nr.to_dict(),
                     "fixed": fx.to_dict() if fx else None})

    print(f"{'query':<18}| {'NeuroRoute tiers':<30}{'esc':>4}{'conf':>6}{'ms':>7}{'$':>10} "
          f"| {'Fixed conf':>10}{'ms':>7}{'$':>10}")
    print("-" * 108)
    for label, nr, fx in rows:
        tiers = " > ".join(t.replace("_FAST", "").replace("_STANDARD", "").replace("_CRITICAL", "")
                           for t in nr.tiers_tried)
        fixed = f"{fx.confidence:>10.2f}{fx.total_ms:>7.0f}{fx.total_cost:>10.6f}" if fx else f"{'-':>10}{'-':>7}{'-':>10}"
        print(f"{label:<18}| {tiers:<30}{nr.escalations:>4}{nr.confidence:>6.2f}{nr.total_ms:>7.0f}"
              f"{nr.total_cost:>10.6f} | {fixed}")
    tot_nr_ms = sum(nr.total_ms for _, nr, fx in rows if fx)
    tot_fx_ms = sum(fx.total_ms for _, _, fx in rows if fx)
    tot_nr = sum(nr.total_cost for _, nr, fx in rows if fx)
    tot_fx = sum(fx.total_cost for _, _, fx in rows if fx)
    print("-" * 108)
    print(f"{'total (6 queries)':<18}| {'':<30}{'':>4}{'':>6}{tot_nr_ms:>7.0f}{tot_nr:>10.6f} | "
          f"{'':>10}{tot_fx_ms:>7.0f}{tot_fx:>10.6f}")

    print("\nAnswers (first line) and how NeuroRoute stopped:")
    for label, nr, fx in rows:
        print(f"\n[{label}]")
        print(f"  NR   : {first_line(nr.answer)[:140]}")
        if fx:
            print(f"  Fixed: {first_line(fx.answer)[:140]}")
        path = [f"{n.name}({n.ms:.0f}ms)" for n in nr.nodes if n.kind not in ("confidence",)]
        print(f"  NR nodes: {' -> '.join(path)}")
        print(f"  NR stop : {nr.stop_reason}")

    (out_dir / "phase5_compare.json").write_text(json.dumps(dump, indent=2) + "\n", encoding="utf-8")
    print(f"\nfull traces: {out_dir / 'phase5_compare.json'}")


if __name__ == "__main__":
    main()
