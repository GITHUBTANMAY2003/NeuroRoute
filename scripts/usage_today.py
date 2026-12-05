"""Print today's real API calls and tokens per model from usage.jsonl."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute import config  # noqa: E402

# Groq free tier per model: 1K requests/day, 200K tokens/day.
DAILY = {m: (1_000, 200_000) for m in config.GROQ_MODELS}


def main() -> None:
    today = date.today().isoformat()
    stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    if config.USAGE_LOG.exists():
        for line in config.USAGE_LOG.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not str(row.get("ts", "")).startswith(today):
                continue
            s = stats[row.get("model", "?")]
            s["calls"] += 1
            s["failed"] += 0 if row.get("ok") else 1
            s["tokens_in"] += row.get("tokens_in", 0)
            s["tokens_out"] += row.get("tokens_out", 0)

    print(f"Usage for {today} ({config.USAGE_LOG.name})")
    if not stats:
        print("  no API calls logged today")
        return
    header = f"{'model':<24}{'calls':>7}{'failed':>8}{'tok_in':>10}{'tok_out':>10}{'tok_total':>11}  daily left (req / tok)"
    print(header)
    print("-" * len(header))
    for model in sorted(stats):
        s = stats[model]
        total = s["tokens_in"] + s["tokens_out"]
        left = ""
        if model in DAILY:
            req_cap, tok_cap = DAILY[model]
            left = f"{req_cap - s['calls']:,} / {tok_cap - total:,}"
        print(f"{model:<24}{s['calls']:>7}{s['failed']:>8}{s['tokens_in']:>10,}"
              f"{s['tokens_out']:>10,}{total:>11,}  {left}")


if __name__ == "__main__":
    main()
