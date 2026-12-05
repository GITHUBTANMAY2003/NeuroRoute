"""Re-grade the saved benchmark answers with an independent grader (Gemini).

The main grader and the T2 verifier are the same qwen model, so this asks VISION
(Gemini, which never writes text answers in either system) to grade the same saved
answers against the same references and rubric. No answer is regenerated and
results.jsonl is only read. Writes regrade_gemini.jsonl (both grades per row) and
regrade_summary.json. Stops at the first failed Gemini call; re-run to resume.

  python benchmark/regrade.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.grader import MAX_TOKENS, grader_prompt  # noqa: E402
from neuroroute import clients, config  # noqa: E402
from neuroroute.clients import LLMResult  # noqa: E402

RESULTS_DIR = ROOT / "benchmark" / "results"
SYSTEMS = ("neuroroute", "fixed")


def gemini_judge(system: str, user: str) -> LLMResult:
    """One JSON-mode text call to Gemini through the shared limiter, retry, log and cache."""
    model = config.VISION
    params = {"temperature": 0.0, "max_output_tokens": 2 * MAX_TOKENS,  # room for minimal thinking
              "thinking_level": config.VISION_THINKING_LEVEL}
    key = clients._cache_key({"provider": "gemini-grader", "model": model, "system": system,
                              "user": user, "params": params})
    cached = clients._cache_get(key)
    if cached is not None:
        return cached
    try:
        client = clients._get_gemini_client()
    except clients.MissingKeyError as exc:
        return LLMResult("", 0, 0, 0.0, False, str(exc))

    from google.genai import types

    def do_call() -> tuple[str, int, int]:
        resp = client.models.generate_content(
            model=model,
            contents=[user],
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=params["temperature"],
                max_output_tokens=params["max_output_tokens"],
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(thinking_level=params["thinking_level"]),
            ),
        )
        usage = resp.usage_metadata
        tokens_out = (getattr(usage, "candidates_token_count", 0) or 0) + (
            getattr(usage, "thoughts_token_count", 0) or 0)
        return (resp.text or "").strip(), getattr(usage, "prompt_token_count", 0) or 0, tokens_out

    result = clients._call(model, clients._estimate_tokens(len(system) + len(user), 2 * MAX_TOKENS), do_call)
    clients._cache_put(key, result)
    return result


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def regrade(source: Path, out: Path, judge: Callable[[str, str], LLMResult] = gemini_judge) -> str | None:
    """Grade every saved row not yet in `out`. Returns None when done, else why it stopped."""
    done = {(r["id"], r["system"]) for r in load(out)}
    for row in load(source):
        if (row["id"], row["system"]) in done:
            continue
        r = judge(*grader_prompt(row["query"], row["reference"], row["trace"]["answer"], row["category"]))
        if not r.ok:
            return f"{row['system']} {row['id']}: {r.error}"
        try:
            data = json.loads(r.text)
            verdict = data["correct"]
            if isinstance(verdict, str):
                verdict = {"true": True, "yes": True, "false": False, "no": False}[verdict.strip().lower()]
            if not isinstance(verdict, bool):
                raise TypeError("verdict is not a boolean")
        except (TypeError, ValueError, KeyError):
            return f"{row['system']} {row['id']}: unusable grader JSON: {r.text[:200]!r}"
        graded = {"id": row["id"], "system": row["system"], "category": row["category"],
                  "qwen_correct": row["correct"], "qwen_reason": row["grade_reason"],
                  "gemini_correct": verdict, "gemini_reason": str(data.get("reason", "")).strip(),
                  "gemini_tokens_in": r.tokens_in, "gemini_tokens_out": r.tokens_out}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(graded, ensure_ascii=False) + "\n")
        print(f"{row['system']:<10} {row['id']:<22} qwen {row['correct']!s:<5} gemini {verdict}", flush=True)
    return None


def report(rows: list[dict]) -> dict:
    """Accuracy per system under each grader, and how often the graders agree (pure)."""
    systems = {}
    for system in SYSTEMS:
        rs = [r for r in rows if r["system"] == system]
        if rs:
            q, g = (sum(bool(r[k]) for r in rs) for k in ("qwen_correct", "gemini_correct"))
            systems[system] = {"n": len(rs), "qwen_correct": q, "gemini_correct": g,
                               "qwen_accuracy": round(q / len(rs), 4), "gemini_accuracy": round(g / len(rs), 4)}
    n = len(rows)
    pairs = [(bool(r["qwen_correct"]), bool(r["gemini_correct"])) for r in rows]
    agree = sum(q == g for q, g in pairs)
    q_rate = sum(q for q, _ in pairs) / n if n else 0.0
    g_rate = sum(g for _, g in pairs) / n if n else 0.0
    chance = q_rate * g_rate + (1 - q_rate) * (1 - g_rate)
    agreement = {
        "n": n, "agree": agree, "rate": round(agree / n, 4) if n else 0.0,
        "both_correct": pairs.count((True, True)), "both_wrong": pairs.count((False, False)),
        "qwen_only": pairs.count((True, False)), "gemini_only": pairs.count((False, True)),
        # Cohen's kappa: agreement beyond chance (high base rates inflate the raw rate).
        "kappa": round((agree / n - chance) / (1 - chance), 3) if n and chance < 1 else None,
    }
    return {"grader": config.VISION, "systems": systems, "agreement": agreement}


def main() -> int:
    out = RESULTS_DIR / "regrade_gemini.jsonl"
    stopped = regrade(RESULTS_DIR / "results.jsonl", out)
    rows = load(out)
    if stopped:
        print(f"STOPPED after {len(rows)} rows: {stopped}")
        return 1
    summary = report(rows)
    (RESULTS_DIR / "regrade_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
