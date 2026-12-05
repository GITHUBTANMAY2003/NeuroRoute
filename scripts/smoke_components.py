"""Live Phase 3 check: one retrieval, one web search, one calculator call, one Gemini call.

Cache off so every latency is real. Run: python scripts/smoke_components.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["NEUROROUTE_NO_CACHE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute import config  # noqa: E402
from neuroroute.components.retrieval import build_index, retrieve  # noqa: E402
from neuroroute.components.tools import calculator, web_search  # noqa: E402
from neuroroute.components.vision import describe_image  # noqa: E402


def timed(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - start) * 1000


def main() -> None:
    _, ms = timed(build_index, config.KB_DIR)
    print(f"[index] built chroma_db/ from {len(list(config.KB_DIR.glob('*.md')))} docs in {ms:.0f} ms\n")

    q = "How long is the refund window for card payments?"
    chunks, ms = timed(retrieve, q)
    print(f"[retrieval] {ms:.0f} ms  query={q!r}  -> {len(chunks)} chunks")
    for c in chunks:
        print(f"   - {c[:160]}{'…' if len(c) > 160 else ''}")

    q = "SpaceX Starship latest launch"
    results, ms = timed(web_search, q)
    print(f"\n[web_search] {ms:.0f} ms  query={q!r}  -> {len(results)} results")
    for r in results:
        print(f"   - {r[:180]}{'…' if len(r) > 180 else ''}")

    expr = "17% of 2340"
    out, ms = timed(calculator, expr)
    print(f"\n[calculator] {ms:.2f} ms  {expr!r} -> {out}")

    image = (config.ROOT / "benchmark" / "images" / "receipt.jpg").read_bytes()
    r, ms = timed(describe_image, image, "What is the total on this receipt?")
    print(f"\n[vision, focused] {ms:.0f} ms wall, {r.ms:.0f} ms API  ok={r.ok}  tokens in/out {r.tokens_in}/{r.tokens_out}"
          f"  model={config.VISION}")
    print("   " + r.text.replace("\n", "\n   "))
    if r.error:
        print(f"   error: {r.error}")


if __name__ == "__main__":
    main()
