from __future__ import annotations

import json

import pytest

from benchmark import build_dataset, grader, run_benchmark
from benchmark.run_benchmark import p95, summarize
from neuroroute import config
from neuroroute.clients import LLMResult


def row(id_, system, correct, ms, cost, category="easy", tiers=("T0_FAST",), esc=0, judge=False, src="self"):
    return {"id": id_, "system": system, "category": category, "correct": correct,
            "trace": {"total_ms": ms, "total_cost": cost, "tiers_tried": list(tiers), "escalations": esc,
                      "judge_ran": judge, "confidence_source": src, "confidence": 0.9}}


# --- Plan-listed test -----------------------------------------------------------

def test_summary_math():
    rows = [
        row("a", "neuroroute", True, 100.0, 0.001),
        row("b", "neuroroute", False, 200.0, 0.002, category="math", tiers=("T0_FAST", "T1_STANDARD"), esc=1,
            judge=True),
        row("c", "neuroroute", True, 600.0, 0.003, category="math", tiers=("T2_CRITICAL",), src="verifier"),
    ]
    s = summarize(rows)["systems"]["neuroroute"]
    assert s["n"] == 3 and s["correct"] == 2
    assert s["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["avg_ms"] == 300.0
    assert s["p95_ms"] == 600.0
    assert s["total_cost"] == pytest.approx(0.006)
    assert s["tier_distribution"] == {"T0_FAST": 1, "T1_STANDARD": 1, "T2_CRITICAL": 1}
    assert s["start_tier_distribution"] == {"T0_FAST": 2, "T2_CRITICAL": 1}
    assert (s["escalations"], s["queries_escalated"]) == (1, 1)
    assert s["judge_call_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["accuracy_by_category"] == {"easy": {"n": 1, "correct": 1, "accuracy": 1.0},
                                         "math": {"n": 2, "correct": 1, "accuracy": 0.5}}
    assert s["confidence_sources"] == {"self": 2, "verifier": 1}


# --- More summary coverage ------------------------------------------------------

def test_escalations_by_type():
    a = row("a", "neuroroute", True, 1, 0, esc=1)
    a["trace"]["escalation_types"] = ["evidence"]
    b = row("b", "neuroroute", True, 1, 0, esc=2)
    b["trace"]["escalation_types"] = ["tier", "evidence"]
    c = row("c", "neuroroute", True, 1, 0, esc=1)  # old rows without types count as tier
    s = summarize([a, b, c])["systems"]["neuroroute"]
    assert s["escalations_by_type"] == {"evidence": 2, "tier": 2} and s["escalations"] == 4


def test_p95_nearest_rank():
    assert p95([]) == 0.0
    assert p95([5.0]) == 5.0
    assert p95(list(range(1, 21))) == 19  # ceil(0.95*20)=19th value
    assert p95(list(range(1, 101))) == 95


def test_grade_errors_excluded_from_accuracy():
    s = summarize([row("a", "fixed", True, 1, 0), row("b", "fixed", None, 1, 0)])["systems"]["fixed"]
    assert (s["graded"], s["grade_errors"], s["accuracy"]) == (1, 1, 1.0)


def test_comparison_on_common_ids():
    rows = [row("a", "neuroroute", True, 100, 0.001), row("b", "neuroroute", True, 100, 0.001),
            row("a", "fixed", True, 400, 0.004, tiers=("FIXED",)), row("b", "fixed", False, 400, 0.004,
                                                                       tiers=("FIXED",))]
    c = summarize(rows)["comparison_on_common_ids"]
    assert c["n"] == 2
    assert c["cost_saved_pct"] == 75.0 and c["latency_saved_pct"] == 75.0
    assert c["accuracy_delta_pts"] == 50.0


def test_single_system_has_no_comparison():
    out = summarize([row("a", "fixed", True, 1, 0)])
    assert "comparison_on_common_ids" not in out and list(out["systems"]) == ["fixed"]


# --- Dataset --------------------------------------------------------------------

def test_dataset_counts_and_fields():
    rows = run_benchmark.load_dataset()
    assert len(rows) == 50
    counts = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
        assert r["query"] and r["reference"] and r["id"]
    assert counts == build_dataset.EXPECTED
    assert len({r["id"] for r in rows}) == 50
    for r in rows:
        if "image" in r:
            assert (config.ROOT / "benchmark" / "images" / r["image"]).exists()


def test_dataset_first_rows_mix_categories():
    assert len({r["category"] for r in run_benchmark.load_dataset(limit=8)}) == 8


# --- Grader ---------------------------------------------------------------------

def _fake_grader(monkeypatch, text, ok=True):
    calls = []

    def fake(model, messages, max_tokens=512, json_mode=False, temperature=0.2, reasoning_effort=None):
        calls.append({"model": model, "messages": messages, "json_mode": json_mode})
        return LLMResult(text if ok else "", 400, 20, 120.0, ok, None if ok else "429")

    monkeypatch.setattr(grader, "groq_chat", fake)
    return calls


def test_grader_uses_qwen_json_and_category_rubric(monkeypatch):
    calls = _fake_grader(monkeypatch, json.dumps({"correct": True, "reason": "matches"}))
    g = grader.grade_detailed("Who is the CEO of NovaPay?", "Not in the KB", "I don't have that.", "novapay_uncovered")
    assert g.correct is True and g.reason == "matches" and g.cost_usd > 0
    assert calls[0]["model"] == "qwen/qwen3.8-27b" and calls[0]["json_mode"]
    assert "invented specific" in calls[0]["messages"][0]["content"]


@pytest.mark.parametrize("text,ok,expected", [
    ('{"correct": false, "reason": "wrong"}', True, False),
    ('{"correct": "yes"}', True, True),
    ("not json", True, None),
    ("", False, None),
])
def test_grader_verdicts(monkeypatch, text, ok, expected):
    _fake_grader(monkeypatch, text, ok)
    assert grader.grade_detailed("q", "r", "a").correct is expected
    assert grader.grade("q", "r", "a") is bool(expected)


# --- Runner: resume, limit, system ------------------------------------------------

def test_runner_resumes_and_respects_limit_and_system(monkeypatch, tmp_path):
    ran = []

    def fake_run_one(system, r, strictness=0.0):
        ran.append((system, r["id"]))
        return {**row(r["id"], system, True, 10.0, 0.0001, category=r["category"]), "query": r["query"]}

    monkeypatch.setattr(run_benchmark, "run_one", fake_run_one)
    monkeypatch.setattr(run_benchmark.time, "sleep", lambda s: None)
    import neuroroute.router as router

    monkeypatch.setattr(router, "warm_up", lambda: 0.0)

    run_benchmark.main(["--limit", "3", "--system", "neuroroute", "--out", str(tmp_path)])
    assert ran == [("neuroroute", "easy-01"), ("neuroroute", "math-01"), ("neuroroute", "novapay-01")]

    ran.clear()
    run_benchmark.main(["--limit", "4", "--system", "both", "--out", str(tmp_path)])
    assert ran == [("neuroroute", "high_risk-01"), ("fixed", "easy-01"), ("fixed", "math-01"),
                   ("fixed", "novapay-01"), ("fixed", "high_risk-01")]  # first 3 neuroroute rows resumed

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["systems"]["neuroroute"]["n"] == 4 and summary["systems"]["fixed"]["n"] == 4
    assert summary["comparison_on_common_ids"]["n"] == 4
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 8
