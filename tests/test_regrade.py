from __future__ import annotations

import json

from benchmark import grader, regrade
from neuroroute.clients import LLMResult


def saved(id_, system, correct):
    return {"id": id_, "system": system, "category": "math", "query": f"q {id_}", "reference": "4",
            "correct": correct, "grade_reason": "qwen said so", "trace": {"answer": f"answer {id_} {system}"}}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def ok(correct):
    return LLMResult(json.dumps({"correct": correct, "reason": "r"}), 200, 20, 500.0, True, None)


def test_regrade_uses_the_same_rubric_on_the_saved_answer_and_keeps_both_grades(tmp_path):
    src, out = tmp_path / "results.jsonl", tmp_path / "regrade.jsonl"
    write(src, [saved("a", "neuroroute", True)])
    before = src.read_bytes()
    prompts = []

    def judge(system, user):
        prompts.append((system, user))
        return ok(False)

    assert regrade.regrade(src, out, judge) is None
    system, user = prompts[0]
    assert system == grader.GRADER_SYSTEM + "\nCategory rule: " + grader.RUBRIC["math"]
    assert "answer a neuroroute" in user and "REFERENCE:\n4" in user
    [row] = regrade.load(out)
    assert (row["qwen_correct"], row["gemini_correct"]) == (True, False)
    assert src.read_bytes() == before  # saved results are never rewritten


def test_regrade_stops_at_the_first_failed_call_and_resumes(tmp_path):
    src, out = tmp_path / "results.jsonl", tmp_path / "regrade.jsonl"
    write(src, [saved(i, "fixed", True) for i in "abc"])
    replies = [ok(True), LLMResult("", 0, 0, 1.0, False, "429 RESOURCE_EXHAUSTED")]
    calls = []

    def blocked(system, user):
        calls.append(user)
        return replies.pop(0)

    assert "429" in regrade.regrade(src, out, blocked)
    assert len(calls) == 2 and [r["id"] for r in regrade.load(out)] == ["a"]

    calls.clear()
    assert regrade.regrade(src, out, lambda s, u: (calls.append(u), ok(True))[1]) is None
    assert len(calls) == 2 and [r["id"] for r in regrade.load(out)] == ["a", "b", "c"]


def test_report_gives_accuracy_per_grader_and_agreement():
    def g(system, qwen, gemini):
        return {"id": "x", "system": system, "category": "math", "qwen_correct": qwen, "gemini_correct": gemini}

    rep = regrade.report([g("neuroroute", True, True), g("neuroroute", True, False),
                          g("fixed", False, False), g("fixed", False, True)])
    assert rep["systems"]["neuroroute"] == {"n": 2, "qwen_correct": 2, "gemini_correct": 1,
                                            "qwen_accuracy": 1.0, "gemini_accuracy": 0.5}
    assert rep["systems"]["fixed"]["gemini_accuracy"] == 0.5
    assert rep["agreement"] == {"n": 4, "agree": 2, "rate": 0.5, "both_correct": 1, "both_wrong": 1,
                                "qwen_only": 1, "gemini_only": 1, "kappa": 0.0}
