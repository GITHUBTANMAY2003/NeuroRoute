"""Run the benchmark: NeuroRoute run() and/or the fixed baseline run_fixed().

Resumable: rows already in results.jsonl (same id + system) are skipped.
Writes results/results.jsonl (trace + grade per row) and results/summary.json.

  python benchmark/run_benchmark.py --limit 5 --system neuroroute
  python benchmark/run_benchmark.py --system fixed
  python benchmark/run_benchmark.py --summary-only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.grader import grade_detailed  # noqa: E402

DATASET = ROOT / "benchmark" / "dataset.jsonl"
IMAGES = ROOT / "benchmark" / "images"
RESULTS_DIR = ROOT / "benchmark" / "results"
SYSTEMS = ("neuroroute", "fixed")


# --- Summary (pure; unit-tested) ------------------------------------------------

def p95(values: list[float]) -> float:
    """95th percentile, nearest-rank method."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(math.ceil(0.95 * len(ordered)) - 1, 0)]


def _system_summary(rows: list[dict]) -> dict:
    graded = [r for r in rows if r.get("correct") is not None]
    correct = sum(1 for r in graded if r["correct"])
    ms = [r["trace"]["total_ms"] for r in rows]
    cost = [r["trace"]["total_cost"] for r in rows]
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in graded:
        by_cat[r["category"]].append(r)
    escalations = [r["trace"].get("escalations", 0) for r in rows]
    return {
        "n": len(rows),
        "graded": len(graded),
        "grade_errors": len(rows) - len(graded),
        "correct": correct,
        "accuracy": round(correct / len(graded), 4) if graded else 0.0,
        "avg_ms": round(sum(ms) / len(ms), 1) if ms else 0.0,
        "p95_ms": round(p95(ms), 1),
        "total_cost": round(sum(cost), 8),
        "avg_cost": round(sum(cost) / len(cost), 8) if cost else 0.0,
        "tier_distribution": dict(Counter(r["trace"]["tiers_tried"][-1] for r in rows if r["trace"]["tiers_tried"])),
        "start_tier_distribution": dict(Counter(r["trace"]["tiers_tried"][0] for r in rows if r["trace"]["tiers_tried"])),
        "escalations": sum(escalations),
        "queries_escalated": sum(1 for e in escalations if e > 0),
        "escalations_by_type": dict(Counter(
            kind for r in rows for kind in (r["trace"].get("escalation_types")
                                            or ["tier"] * r["trace"].get("escalations", 0)))),
        "judge_call_rate": round(sum(1 for r in rows if r["trace"].get("judge_ran")) / len(rows), 4) if rows else 0.0,
        "confidence_sources": dict(Counter(r["trace"].get("confidence_source") or "-" for r in rows)),
        "accuracy_by_category": {
            cat: {"n": len(rs), "correct": sum(1 for r in rs if r["correct"]),
                  "accuracy": round(sum(1 for r in rs if r["correct"]) / len(rs), 4)}
            for cat, rs in sorted(by_cat.items())
        },
    }


def summarize(rows: list[dict]) -> dict:
    """Per-system metrics, plus a comparison when both systems ran on the same ids."""
    out: dict = {"generated": datetime.now().isoformat(timespec="seconds"), "systems": {}}
    for system in SYSTEMS:
        sys_rows = [r for r in rows if r["system"] == system]
        if sys_rows:
            out["systems"][system] = _system_summary(sys_rows)
    nr = {r["id"]: r for r in rows if r["system"] == "neuroroute"}
    fx = {r["id"]: r for r in rows if r["system"] == "fixed"}
    common = sorted(set(nr) & set(fx))
    if common:
        a, b = _system_summary([nr[i] for i in common]), _system_summary([fx[i] for i in common])
        out["comparison_on_common_ids"] = {
            "n": len(common),
            "neuroroute": {k: a[k] for k in ("accuracy", "avg_ms", "p95_ms", "total_cost")},
            "fixed": {k: b[k] for k in ("accuracy", "avg_ms", "p95_ms", "total_cost")},
            "cost_saved_pct": round(100 * (1 - a["total_cost"] / b["total_cost"]), 1) if b["total_cost"] else 0.0,
            "latency_saved_pct": round(100 * (1 - a["avg_ms"] / b["avg_ms"]), 1) if b["avg_ms"] else 0.0,
            "accuracy_delta_pts": round(100 * (a["accuracy"] - b["accuracy"]), 1),
        }
    return out


# --- Runner ---------------------------------------------------------------------

def load_dataset(limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_one(system: str, row: dict, strictness: float = 0.0) -> dict:
    from neuroroute.baseline import run_fixed
    from neuroroute.router import run

    image = (IMAGES / row["image"]).read_bytes() if row.get("image") else None
    start = time.perf_counter()
    trace = run(row["query"], image, strictness=strictness) if system == "neuroroute" else run_fixed(row["query"], image)
    wall_ms = (time.perf_counter() - start) * 1000
    g = grade_detailed(row["query"], row["reference"], trace.answer, row["category"])
    return {
        "id": row["id"], "category": row["category"], "system": system, "query": row["query"],
        "reference": row["reference"], "correct": g.correct, "grade_reason": g.reason,
        "grade_cost": g.cost_usd, "wall_ms": round(wall_ms, 1), "trace": trace.to_dict(),
        "ts": datetime.now().isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="only the first N dataset rows")
    ap.add_argument("--system", choices=(*SYSTEMS, "both"), default="both")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between rows (rate limits)")
    ap.add_argument("--strictness", type=float, default=0.0, help="NeuroRoute threshold boost")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--summary-only", action="store_true", help="just rebuild summary.json")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    results_path, summary_path = args.out / "results.jsonl", args.out / "summary.json"

    if not args.summary_only:
        from neuroroute.router import warm_up

        print(f"warm_up: {warm_up():.0f} ms")
        systems = SYSTEMS if args.system == "both" else (args.system,)
        done = {(r["id"], r["system"]) for r in load_results(results_path)}
        dataset = load_dataset(args.limit)
        first = True
        for system in systems:
            for row in dataset:
                if (row["id"], system) in done:
                    print(f"skip {system:<10} {row['id']} (already in results)")
                    continue
                if not first:
                    time.sleep(args.sleep)
                first = False
                result = run_one(system, row, args.strictness)
                with open(results_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                t = result["trace"]
                mark = {True: "OK ", False: "BAD", None: "ERR"}[result["correct"]]
                print(f"{mark} {system:<10} {row['id']:<22} {' > '.join(t['tiers_tried']):<26} "
                      f"conf {t['confidence']:.2f} ({t.get('confidence_source') or '-'}) "
                      f"{t['total_ms']:>6.0f} ms ${t['total_cost']:.6f}")

    summary = summarize(load_results(results_path))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
