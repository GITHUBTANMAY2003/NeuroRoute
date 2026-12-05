"""Live Phase 4 check: estimate -> build_graph -> execute on 6 queries.

Run: python scripts/pipeline_demo.py   (add NEUROROUTE_NO_CACHE=1 for fresh latencies)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute import config  # noqa: E402
from neuroroute.estimator import estimate  # noqa: E402
from neuroroute.executor import execute  # noqa: E402
from neuroroute.graph import build_graph  # noqa: E402
from neuroroute.trace import Trace  # noqa: E402

RECEIPT = config.ROOT / "benchmark" / "images" / "receipt.jpg"
QUERIES: list[tuple[str, str, Path | None]] = [
    ("trivial", "What is the capital of France?", None),
    ("math", "What is 17% of 2340?", None),
    ("NovaPay KB", "How long is the refund window for card payments at NovaPay?", None),
    ("news", "What's the latest news on the SpaceX Starship launch?", None),
    ("medical", "What dosage of ibuprofen is safe to take with warfarin?", None),
    ("image", "What is the total on this receipt?", RECEIPT),
]


def main() -> None:
    for i, (kind, query, image_path) in enumerate(QUERIES, 1):
        image = image_path.read_bytes() if image_path else None
        trace = Trace(query=query, has_image=image is not None)
        start = time.perf_counter()
        e = estimate(query, image is not None, trace)
        graph = build_graph(e)
        answer = execute(graph, query, image, trace)
        wall = (time.perf_counter() - start) * 1000

        print(f"{'=' * 100}\n{i}. [{kind}] {query}" + (f"  + image {image_path.name}" if image_path else ""))
        print(f"   tier: {graph.tier.value}   source: {e.source}   graph: {' -> '.join(graph.labels())}")
        print(f"   {'node':<16}{'model':<24}{'ms':>8}{'tok in/out':>13}{'$':>11}  note")
        for n in trace.nodes:
            tok = f"{n.tokens_in}/{n.tokens_out}" if n.model else "-"
            print(f"   {n.name:<16}{(n.model or '-'):<24}{n.ms:>8.0f}{tok:>13}{n.cost_usd:>11.6f}  {n.note[:60]}")
        if any(n.kind == "verify" for n in graph.nodes):
            print(f"   {'verify':<16}{config.VERIFIER:<24}{'-':>8}{'-':>13}{'-':>11}  not run: Phase 5 confidence step")
        print(f"   TOTAL {trace.total_ms:.0f} ms (wall {wall:.0f} ms), ${trace.total_cost:.6f}")
        lines = [ln for ln in answer.splitlines() if ln.strip()][:2] or ["(empty answer)"]
        for ln in lines:
            print(f"   > {ln[:150]}")


if __name__ == "__main__":
    main()
