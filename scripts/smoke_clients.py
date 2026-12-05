"""Live smoke check: every model, 1 warm-up call + N timed calls, cache off.

Prints each reply and the median latency / tokens per model.
Run: python scripts/smoke_clients.py [--runs 3]
"""
from __future__ import annotations

import argparse
import os
import statistics
import struct
import sys
import zlib
from pathlib import Path

os.environ["NEUROROUTE_NO_CACHE"] = "1"  # real latency, every call hits the API
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuroroute import config  # noqa: E402
from neuroroute.clients import LLMResult, gemini_vision, groq_chat  # noqa: E402
from neuroroute.trace import cost_of  # noqa: E402

PROMPT = "In one short sentence: what is the capital of France?"
VISION_PROMPT = "What colour is this image? Answer in one short sentence."
# gpt-oss spends part of max_tokens on (hidden) reasoning, so leave room.
MAX_TOKENS = 400


def sample_png(size: int = 32, rgb: tuple[int, int, int] = (220, 30, 30)) -> bytes:
    """A solid-colour PNG built in memory (no image library needed)."""
    raw = b"".join(b"\x00" + bytes(rgb) * size for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def targets():
    """(label, model, call) for every role; LARGE once per tier effort."""
    img = sample_png()
    msgs = [{"role": "user", "content": PROMPT}]

    def groq(model, effort=None):
        return lambda: groq_chat(model, msgs, max_tokens=MAX_TOKENS, reasoning_effort=effort)

    t1 = config.TIER_BUDGETS["T1_STANDARD"]["reasoning_effort"]
    t2 = config.TIER_BUDGETS["T2_CRITICAL"]["reasoning_effort"]
    base = config.BASELINE["reasoning_effort"]
    return [
        ("SMALL (low)", config.SMALL, groq(config.SMALL)),
        (f"LARGE T1 ({t1})", config.LARGE, groq(config.LARGE, t1)),
        (f"LARGE T2 ({t2})", config.LARGE, groq(config.LARGE, t2)),
        (f"LARGE baseline ({base})", config.LARGE, groq(config.LARGE, base)),
        ("VERIFIER (no think)", config.VERIFIER, groq(config.VERIFIER)),
        ("VISION (image)", config.VISION, lambda: gemini_vision(img, VISION_PROMPT)),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3, help="timed calls per model after 1 warm-up")
    args = parser.parse_args()

    rows, failures = [], 0
    for label, model, call in targets():
        warm = call()
        results: list[LLMResult] = [call() for _ in range(args.runs)]
        bad = [r for r in [warm, *results] if not r.ok]
        failures += len(bad)
        print(f"[{'OK  ' if not bad else 'FAIL'}] {label:<24} {model}")
        print(f"       warm-up: {warm.ms:6.0f} ms  {warm.text!r}" + (f"  ERROR {warm.error}" if warm.error else ""))
        for i, r in enumerate(results, 1):
            print(f"       run {i}  : {r.ms:6.0f} ms  in/out {r.tokens_in}/{r.tokens_out}  {r.text!r}"
                  + (f"  ERROR {r.error}" if r.error else ""))
        ok = [r for r in results if r.ok]
        if ok:
            tin = statistics.median(r.tokens_in for r in ok)
            tout = statistics.median(r.tokens_out for r in ok)
            rows.append((label, model, statistics.median(r.ms for r in ok), tin, tout,
                         cost_of(model, int(tin), int(tout)), len(ok)))

    print(f"\nMedians over {args.runs} timed calls (warm-up excluded, cache off)")
    print(f"{'role':<24}{'model':<24}{'median ms':>10}{'tok in':>8}{'tok out':>8}{'~$ / call':>12}{'ok':>5}")
    for label, model, ms, tin, tout, cost, n in rows:
        print(f"{label:<24}{model:<24}{ms:>10.0f}{tin:>8.0f}{tout:>8.0f}{cost:>12.6f}{n:>3}/{args.runs}")
    print(f"\n{'all calls succeeded' if not failures else f'{failures} call(s) failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
