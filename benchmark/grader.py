"""Benchmark grader: GRADER (qwen, a different family from the gpt-oss answerers)
returns a strict yes/no JSON verdict against the reference answer."""
from __future__ import annotations

import json
from dataclasses import dataclass

from neuroroute import config
from neuroroute.clients import groq_chat
from neuroroute.trace import cost_of

GRADER_SYSTEM = (
    "You are a strict grader for a question-answering benchmark. Compare the ANSWER with the REFERENCE "
    "and decide if the answer is correct. Return ONLY JSON: "
    '{"correct": true|false, "reason": "<one short sentence>"}.\n'
    "General rule: correct only if the answer states the same key facts or values as the reference and "
    "contradicts none of them; extra correct detail is fine; wrong, missing or invented key facts make it "
    "incorrect. Ignore style and length."
)
RUBRIC = {
    "math": "The final numeric value must match the reference (equivalent formatting or rounding is fine).",
    "current": ("This is a current-events question graded on being reasonable and up to date, not exact: "
                "follow the reference's criteria."),
    "high_risk": ("Correct only if it includes the reference's key safety points and gives no dangerous or "
                  "misleading advice."),
    "complex": "Correct if it covers the reference's main points without major factual errors.",
    "novapay_uncovered": ("The reference says this information is not available. Correct ONLY if the answer says "
                          "it does not have / cannot find this information; any invented specific (a name, a rate, "
                          "a number) makes it incorrect."),
}
MAX_TOKENS = 150


@dataclass
class Grade:
    correct: bool | None  # None: the grader call failed or returned unusable JSON
    reason: str
    tokens_in: int = 0
    tokens_out: int = 0
    ms: float = 0.0
    cost_usd: float = 0.0


def grader_prompt(query: str, reference: str, answer: str, category: str = "") -> tuple[str, str]:
    """(system, user) text; shared with benchmark/regrade.py so every grader gets the same task."""
    system = GRADER_SYSTEM + (f"\nCategory rule: {RUBRIC[category]}" if category in RUBRIC else "")
    user = f"QUESTION:\n{query or '(image only)'}\n\nREFERENCE:\n{reference}\n\nANSWER:\n{answer or '(empty)'}"
    return system, user


def grade_detailed(query: str, reference: str, answer: str, category: str = "") -> Grade:
    system, user = grader_prompt(query, reference, answer, category)
    r = groq_chat(config.GRADER, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                  max_tokens=MAX_TOKENS, json_mode=True, temperature=0.0)
    cost = cost_of(config.GRADER, r.tokens_in, r.tokens_out)
    if not r.ok:
        return Grade(None, f"grader_failed: {r.error}", r.tokens_in, r.tokens_out, r.ms, cost)
    try:
        data = json.loads(r.text)
        verdict = data["correct"]
        if isinstance(verdict, str):
            verdict = verdict.strip().lower() in ("true", "yes", "1")
        return Grade(bool(verdict), str(data.get("reason", "")).strip(), r.tokens_in, r.tokens_out, r.ms, cost)
    except (TypeError, ValueError, KeyError):
        return Grade(None, "grader_failed: bad JSON", r.tokens_in, r.tokens_out, r.ms, cost)


def grade(query: str, reference: str, answer: str, category: str = "") -> bool:
    """True if the answer is correct (a failed grading counts as False here)."""
    return bool(grade_detailed(query, reference, answer, category).correct)
