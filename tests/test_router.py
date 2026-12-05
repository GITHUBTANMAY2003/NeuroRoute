from __future__ import annotations

import json

import pytest

from neuroroute import baseline, confidence, config, executor, router
from neuroroute.clients import LLMResult
from neuroroute.confidence import self_confidence, split_answer
from neuroroute.estimator import Estimate


def answer_with(conf, text="Answer text.", ms=200.0):
    body = text if conf is None else f"{text}\n{{\"confidence\": {conf}}}"
    return LLMResult(body, 300, 40, ms, True, None)


class World:
    """Mocks the estimator, every answer call, the verifier and the components."""

    def __init__(self, monkeypatch, estimate: Estimate, answers, verdicts=None, retrievals=None, searches=None):
        self.answer_calls: list[dict] = []
        self.verify_calls: list[dict] = []
        self.retrieve_calls = 0
        self.search_calls = 0
        self.vision_calls = 0
        self._answers = list(answers)
        self._verdicts = list(verdicts or [])
        self.estimate_calls = 0
        # Per-call results (last one repeats): scored chunks, and search result lists.
        self._retrievals = list(retrievals or [[("[NovaPay Refund Policy] Card refunds within 45 days.", 0.8)]])
        self._searches = list(searches or [["result — snippet (https://x)"]])
        self.retrieve_ks: list[int] = []
        self.search_backends: list = []

        def fake_estimate(query, has_image, trace):
            self.estimate_calls += 1
            trace.estimate = estimate
            return estimate

        def fake_answer(model, messages, max_tokens=512, json_mode=False, temperature=0.2, reasoning_effort=None):
            self.answer_calls.append({"model": model, "effort": reasoning_effort, "max_tokens": max_tokens,
                                      "messages": messages})
            return self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]

        def fake_verifier(model, messages, max_tokens=512, json_mode=False, temperature=0.2, reasoning_effort=None):
            self.verify_calls.append({"model": model, "json_mode": json_mode, "messages": messages})
            v = self._verdicts.pop(0) if len(self._verdicts) > 1 else self._verdicts[0]
            return v if isinstance(v, LLMResult) else LLMResult(json.dumps(v), 500, 30, 150.0, True, None)

        def fake_retrieve(q, k=3):
            self.retrieve_calls += 1
            self.retrieve_ks.append(k)
            return self._retrievals.pop(0) if len(self._retrievals) > 1 else self._retrievals[0]

        def fake_search(q, n=3, backends=None):
            self.search_calls += 1
            self.search_backends.append(backends)
            res = self._searches.pop(0) if len(self._searches) > 1 else self._searches[0]
            return res, ("tavily" if backends is None else backends[0]) if res else ""

        def fake_vision(img, q):
            self.vision_calls += 1
            return LLMResult("TOTAL $43.84", 1100, 20, 900.0, True, None)

        monkeypatch.setattr(router, "estimate", fake_estimate)
        monkeypatch.setattr(executor, "groq_chat", fake_answer)
        monkeypatch.setattr(confidence, "groq_chat", fake_verifier)
        monkeypatch.setattr(executor, "retrieve_scored", fake_retrieve)
        monkeypatch.setattr(executor, "web_search_detailed", fake_search)
        monkeypatch.setattr(executor, "describe_image", fake_vision)


def est(complexity=0.1, risk=0.0, retrieval=False, tool="none", vision=False) -> Estimate:
    return Estimate(complexity, risk, retrieval, tool, vision, "rules")


# --- Plan-listed tests ----------------------------------------------------------

def test_confident_t0_stops(monkeypatch):
    World(monkeypatch, est(), [answer_with(0.9)])
    t = router.run("What is the capital of France?")
    assert t.escalations == 0
    assert t.tiers_tried == ["T0_FAST"]
    assert t.confidence == 0.9
    assert t.answer == "Answer text."


def test_low_confidence_escalates(monkeypatch):
    w = World(monkeypatch, est(), [answer_with(0.4, "first"), answer_with(0.85, "second")])
    t = router.run("q")
    assert t.tiers_tried == ["T0_FAST", "T1_STANDARD"]
    assert t.escalations == 1 and t.confidence == 0.85 and t.answer == "second"
    assert [c["model"] for c in w.answer_calls] == [config.SMALL, config.LARGE]
    assert [c["effort"] for c in w.answer_calls] == ["low", "low"]


def test_escalation_capped_at_two(monkeypatch):
    w = World(monkeypatch, est(), [answer_with(0.2, "a0"), answer_with(0.2, "a1"), answer_with(0.2, "a2"),
                                   answer_with(0.2, "a3")],
              verdicts=[{"score": 0.2, "feedback": "wrong"}])
    t = router.run("q")
    assert t.escalations == 2
    assert t.tiers_tried == ["T0_FAST", "T1_STANDARD", "T2_CRITICAL"]
    assert t.answer == "a3"  # last answer: the T2 repair
    assert len(w.answer_calls) == 4


def test_bad_rating_json_defaults_half(monkeypatch):
    World(monkeypatch, est(), [answer_with(None, "no json here"), answer_with(0.9)])
    t = router.run("q")
    first_conf_note = next(n.note for n in t.nodes if n.name == "confidence")
    assert "0.50 set by self" in first_conf_note
    assert t.tiers_tried == ["T0_FAST", "T1_STANDARD"]


# --- Confidence scoring ---------------------------------------------------------

@pytest.mark.parametrize("raw,answer,score", [
    ('Paris.\n{"confidence": 0.95}', "Paris.", 0.95),
    ('Paris. {"confidence":0.8}', "Paris.", 0.8),
    ('Paris.\n```json\n{"confidence": 0.9}\n```', "Paris.", 0.9),
    ('Paris.\n**Confidence:** {"confidence": 85}', "Paris.", 0.85),
    ("Paris.", "Paris.", 0.5),                                       # missing -> 0.5
    ('Paris.\n{"confidence": "high"}', "Paris.", 0.5),               # bad -> 0.5
    ("I don't know the answer.\n{\"confidence\": 0.9}", "I don't know the answer.", 0.3),
    ("I'm not sure, maybe 42.\n{\"confidence\": 0.8}", "I'm not sure, maybe 42.", 0.8),  # hedging: evidence
    ('{"confidence": 0.9}', "", 0.0),                                # empty answer
])
def test_split_and_self_confidence(raw, answer, score):
    a, rating = split_answer(raw)
    assert a == answer
    assert "confidence\"" not in a
    assert self_confidence(a, rating) == score


def test_user_never_sees_confidence_json(monkeypatch):
    World(monkeypatch, est(), [answer_with(0.9, "Paris is the capital.")])
    t = router.run("q")
    assert t.answer == "Paris is the capital." and "{" not in t.answer


def test_answer_prompt_asks_for_confidence(monkeypatch):
    w = World(monkeypatch, est(), [answer_with(0.9)])
    router.run("q")
    assert '{"confidence"' in w.answer_calls[0]["messages"][0]["content"]


def test_idk_answer_escalates(monkeypatch):
    World(monkeypatch, est(), [answer_with(0.95, "I don't know."), answer_with(0.9, "It is 42.")])
    t = router.run("q")
    assert t.tiers_tried == ["T0_FAST", "T1_STANDARD"] and t.answer == "It is 42."


# --- T2 verifier and repair -------------------------------------------------------

def test_t2_verifier_score_counts_and_is_recorded(monkeypatch):
    w = World(monkeypatch, est(risk=0.9), [answer_with(0.3)], verdicts=[{"score": 0.9, "feedback": ""}])
    t = router.run("ibuprofen with warfarin?")
    assert t.tiers_tried == ["T2_CRITICAL"] and t.confidence == 0.9  # verifier wins over self 0.3
    v = next(n for n in t.nodes if n.kind == "verify")
    assert (v.model, v.tokens_in, v.ms) == (config.VERIFIER, 500, 150.0) and v.cost_usd > 0
    assert w.verify_calls[0]["model"] == "qwen/qwen3.8-27b" and w.verify_calls[0]["json_mode"]
    assert w.answer_calls[0]["effort"] == "medium" and w.answer_calls[0]["max_tokens"] == 2048
    assert t.confidence_source == "verifier"


def test_t2_verifier_sees_context(monkeypatch):
    w = World(monkeypatch, est(risk=0.9, retrieval=True), [answer_with(0.9)],
              verdicts=[{"score": 0.95, "feedback": ""}])
    router.run("NovaPay refund rules for a lawsuit?")
    assert "45 days" in w.verify_calls[0]["messages"][-1]["content"]


def test_t2_failed_verification_one_repair_then_stop(monkeypatch):
    w = World(monkeypatch, est(risk=0.9), [answer_with(0.9, "bad answer"), answer_with(0.9, "fixed answer")],
              verdicts=[{"score": 0.4, "feedback": "Missing the bleeding-risk caveat."},
                        {"score": 0.85, "feedback": ""}])
    t = router.run("q")
    assert t.answer == "fixed answer" and t.confidence == 0.85
    assert [n.name for n in t.nodes if n.kind in ("answer", "verify")] == [
        "answer", "verify", "answer_repair", "verify_repair"]
    repair_prompt = w.answer_calls[1]["messages"][-1]["content"]
    assert "Missing the bleeding-risk caveat." in repair_prompt and "bad answer" in repair_prompt
    assert t.escalations == 0
    # medium for the T2 answer, high only in the repair pass
    assert [c["effort"] for c in w.answer_calls] == ["medium", "high"]


def test_t2_repair_still_failing_stops(monkeypatch):
    w = World(monkeypatch, est(risk=0.9), [answer_with(0.9, "a"), answer_with(0.9, "b")],
              verdicts=[{"score": 0.3, "feedback": "wrong"}, {"score": 0.4, "feedback": "still wrong"}])
    t = router.run("q")
    assert len(w.answer_calls) == 2 and len(w.verify_calls) == 2
    assert t.answer == "b" and t.confidence == 0.4
    assert t.stop_reason.startswith("stopped after verification")


def test_verifier_api_failure_falls_back_to_self(monkeypatch):
    World(monkeypatch, est(risk=0.9), [answer_with(0.8)],
          verdicts=[LLMResult("", 0, 0, 50.0, False, "429 RateLimitError")])
    t = router.run("q")
    assert t.confidence == 0.8
    v = next(n for n in t.nodes if n.kind == "verify")
    assert v.note.startswith("verify_failed")


def test_verifier_bad_json_falls_back_to_self(monkeypatch):
    World(monkeypatch, est(risk=0.9), [answer_with(0.8)],
          verdicts=[LLMResult("not json", 10, 5, 50.0, True, None)])
    t = router.run("q")
    assert t.confidence == 0.8


# --- Reuse, latency, strictness ---------------------------------------------------

def test_escalation_reuses_collected_results(monkeypatch):
    w = World(monkeypatch, est(retrieval=True, tool="search", vision=True),
              [answer_with(0.3, "weak"), answer_with(0.9, "good")],
              verdicts=[{"score": 0.9, "feedback": ""}])
    t = router.run("q", image=b"img")
    assert t.tiers_tried == ["T1_STANDARD", "T2_CRITICAL"]
    assert (w.retrieve_calls, w.search_calls, w.vision_calls) == (1, 1, 1)
    reused = [n for n in t.nodes if n.note.startswith("reused from")]
    assert {n.name for n in reused} == {"vision", "retrieval", "tool:search"}
    assert all(n.ms == 0 and n.cost_usd == 0 and n.model is None for n in reused)
    # the reused context still reaches the second answer prompt
    assert "45 days" in w.answer_calls[1]["messages"][-1]["content"]


def test_latency_budget_stops_escalation(monkeypatch):
    World(monkeypatch, est(), [answer_with(0.2, "slow", ms=16_000.0)])
    t = router.run("q")
    assert t.tiers_tried == ["T0_FAST"] and t.escalations == 0
    assert t.stop_reason.startswith("latency budget")


def test_latency_budget_skips_repair(monkeypatch):
    w = World(monkeypatch, est(risk=0.9), [answer_with(0.9, "a", ms=16_000.0)],
              verdicts=[{"score": 0.3, "feedback": "wrong"}])
    t = router.run("q")
    assert len(w.answer_calls) == 1 and "no repair" in t.stop_reason


def test_strictness_raises_threshold_and_escalates(monkeypatch):
    World(monkeypatch, est(), [answer_with(0.85, "t0"), answer_with(0.97, "t1")])
    assert router.run("q").tiers_tried == ["T0_FAST"]  # 0.85 >= 0.70
    World(monkeypatch, est(), [answer_with(0.85, "t0"), answer_with(0.97, "t1")])
    t = router.run("q", strictness=0.25)               # threshold 0.95
    assert t.tiers_tried == ["T0_FAST", "T1_STANDARD"] and t.answer == "t1"


def test_threshold_for():
    from neuroroute.graph import Tier

    assert router.threshold_for(Tier.T0_FAST) == 0.7
    assert router.threshold_for(Tier.T2_CRITICAL) == 0.75
    assert router.threshold_for(Tier.T1_STANDARD, 0.2) == 0.9
    assert router.threshold_for(Tier.T2_CRITICAL, 1.0) == config.MAX_THRESHOLD


def test_trace_dict_has_stop_reason(monkeypatch):
    World(monkeypatch, est(), [answer_with(0.9)])
    d = router.run("q").to_dict()
    assert d["stop_reason"].startswith("confident") and d["tiers_tried"] == ["T0_FAST"]


# --- Evidence-based confidence ----------------------------------------------------

from neuroroute.confidence import evidence_confidence  # noqa: E402


@pytest.mark.parametrize("answer,ctx,expected,source", [
    ("Paris.", {}, 0.99, "self"),
    ("Paris.", {"retrieval_ran": True, "chunks": ["x"], "retrieval_best": 0.8, "retrieval_coverage": 0.3},
     0.5, "retrieval_weak"),
    ("Paris.", {"retrieval_ran": True, "chunks": ["x"], "retrieval_best": 0.2, "retrieval_coverage": 1.0},
     0.5, "retrieval_weak"),
    ("Paris.", {"retrieval_ran": True, "chunks": []}, 0.5, "retrieval_weak"),
    ("Paris.", {"retrieval_ran": True, "chunks": ["x"], "retrieval_best": 0.8, "retrieval_coverage": 0.9},
     0.99, "self"),
    ("Launch went well.", {"search_failed": True}, 0.5, "search_failed"),
    ("A long answer", {"truncated": True}, 0.4, "truncated"),
    ("I'm not sure, but probably Paris.", {}, 0.6, "hedging"),
    ("I cannot verify this, but it was in May.", {}, 0.6, "hedging"),
    ("It depends on your INR level.", {}, 0.6, "hedging"),
    ("I don't know.", {}, 0.3, "idk"),
    ("", {}, 0.0, "empty"),
    ("I'm not sure.", {"truncated": True, "search_failed": True}, 0.4, "truncated"),  # lowest wins
])
def test_evidence_confidence(answer, ctx, expected, source):
    conf, src, signals = evidence_confidence(answer, '{"confidence": 0.99}', ctx)
    assert (conf, src) == (expected, source)
    assert signals[src] == expected and signals["self"] == 0.99


def test_evidence_with_verifier_replaces_self():
    conf, src, signals = evidence_confidence("Fine.", '{"confidence": 0.2}', {}, verifier_score=0.9)
    assert (conf, src) == (0.9, "verifier") and "self" not in signals
    conf, src, _ = evidence_confidence("It depends.", "", {}, verifier_score=0.9)
    assert (conf, src) == (0.6, "hedging")


def test_evidence_tie_prefers_evidence_over_rating():
    conf, src, _ = evidence_confidence("x", '{"confidence": 0.5}', {"search_failed": True})
    assert (conf, src) == (0.5, "search_failed")


WEAK = [("[NovaPay Refund Policy] Card refunds within 45 days.", 0.46)]
CEO = [("[NovaPay Leadership] Our CEO is Ada Park.", 0.7)]


def test_weak_retrieval_escalates_evidence_not_tier(monkeypatch):
    # "Who is the CEO?" -> key term "ceo" is in no chunk -> weak, even after widening.
    w = World(monkeypatch, est(retrieval=True), [answer_with(0.99, "The docs don't say who the CEO is.")],
              retrievals=[WEAK])
    t = router.run("Who is the CEO of NovaPay?")
    assert t.tiers_tried == ["T0_FAST", "T0_FAST"]            # same tier, no bigger model
    assert t.escalations == 1 and t.escalation_types == ["evidence"]
    assert w.retrieve_ks == [3, 8]                            # widened to EVIDENCE_RETRIEVAL_K
    assert [c["model"] for c in w.answer_calls] == [config.SMALL, config.SMALL]
    assert t.stop_reason.startswith("missing_evidence")
    assert t.confidence == 0.5 and t.confidence_source == "retrieval_weak"
    wide = next(n for n in t.nodes if n.name == "retrieval_wide")
    assert "k=8" in wide.note and "still weak" in wide.note
    assert "documentation doesn't cover it" in w.answer_calls[1]["messages"][-1]["content"]
    assert w.verify_calls == []


def test_honest_low_self_rating_on_weak_retrieval_is_still_evidence(monkeypatch):
    # Benchmark run 2: the model said "the docs don't say" and rated itself 0.10, which was
    # below retrieval_weak (0.50) -> the router moved up two tiers. Missing evidence must win.
    w = World(monkeypatch, est(retrieval=True), [answer_with(0.1, "The docs don't say who the CEO is.")],
              retrievals=[WEAK])
    t = router.run("Who is the CEO of NovaPay?")
    assert t.tiers_tried == ["T0_FAST", "T0_FAST"] and t.escalation_types == ["evidence"]
    assert t.stop_reason.startswith("missing_evidence") or t.stop_reason.startswith("stopped after evidence")
    assert all(c["model"] == config.SMALL for c in w.answer_calls)


def test_widened_retrieval_that_finds_it_stops_confident(monkeypatch):
    w = World(monkeypatch, est(retrieval=True), [answer_with(0.99, "a"), answer_with(0.97, "Ada Park.")],
              retrievals=[WEAK, CEO])
    t = router.run("Who is the CEO of NovaPay?")
    assert t.answer == "Ada Park." and t.confidence == 0.97
    assert t.stop_reason.startswith("confident after evidence escalation")
    assert t.to_dict()["escalation_types"] == ["evidence"]


def test_search_failure_retries_backup_source_first(monkeypatch):
    w = World(monkeypatch, est(tool="search"), [answer_with(0.95, "x"), answer_with(0.9, "Launched Dec 4.")],
              searches=[[], ["Starship flight — launched Dec 4 (https://s)"]])
    t = router.run("latest SpaceX news")
    assert t.tiers_tried == ["T1_STANDARD", "T1_STANDARD"] and t.escalation_types == ["evidence"]
    assert w.search_backends == [None, ("ddgs:auto", "tavily")]  # backup source first on the retry
    assert "Starship flight" in w.answer_calls[1]["messages"][-1]["content"]
    assert "live search wasn't available" not in w.answer_calls[1]["messages"][-1]["content"]
    assert t.stop_reason.startswith("confident after evidence escalation")
    assert next(n for n in t.nodes if n.name == "tool:search_retry").note.endswith("via ddgs:auto")


def test_search_failure_twice_stops_missing_evidence(monkeypatch):
    w = World(monkeypatch, est(tool="search"), [answer_with(0.95, "I couldn't check live sources.")],
              searches=[[]])
    t = router.run("latest SpaceX news")
    assert t.tiers_tried == ["T1_STANDARD", "T1_STANDARD"] and t.escalations == 1
    assert t.stop_reason.startswith("missing_evidence") and t.confidence_source == "search_failed"
    assert "even after retrying the backup search source" in w.answer_calls[1]["messages"][-1]["content"]
    assert all(c["model"] == config.LARGE for c in w.answer_calls)


def test_evidence_escalation_at_t2_skips_repair(monkeypatch):
    w = World(monkeypatch, est(risk=0.9, retrieval=True), [answer_with(0.9, "a"), answer_with(0.9, "b")],
              verdicts=[{"score": 0.95, "feedback": ""}], retrievals=[WEAK])
    t = router.run("Can I sue NovaPay over the CEO?")
    assert t.tiers_tried == ["T2_CRITICAL", "T2_CRITICAL"] and t.escalation_types == ["evidence"]
    assert not any(n.name == "answer_repair" for n in t.nodes)   # no repair for missing data
    assert len(w.verify_calls) == 2 and t.stop_reason.startswith("missing_evidence")


def test_low_self_rating_with_strong_evidence_moves_up_a_tier(monkeypatch):
    w = World(monkeypatch, est(retrieval=True), [answer_with(0.2, "unsure"), answer_with(0.95, "ok")],
              retrievals=[[("[NovaPay Refund Policy] CEO Ada Park.", 0.8)]])
    t = router.run("Who is the CEO of NovaPay?")
    # Evidence is fine (strong retrieval); the self-rating 0.2 is the cause -> bigger model.
    assert t.tiers_tried == ["T0_FAST", "T1_STANDARD"] and t.escalation_types == ["tier"]
    assert w.retrieve_ks == [3]  # retrieval reused at T1, not re-run


def test_truncation_moves_up_a_tier(monkeypatch):
    big = LLMResult("long answer cut off", 300, 256, 200.0, True, None)  # tokens_out == T0 max_tokens
    w = World(monkeypatch, est(), [big, answer_with(0.9, "complete")])
    t = router.run("q")
    assert t.tiers_tried == ["T0_FAST", "T1_STANDARD"] and t.escalation_types == ["tier"]
    assert w.answer_calls[1]["model"] == config.LARGE


def test_clean_calc_goes_to_t0(monkeypatch):
    w = World(monkeypatch, est(complexity=0.27, tool="calc"), [answer_with(0.99, "17% of 2340 is 397.8.")])
    t = router.run("What is 17% of 2340?")
    assert t.tiers_tried == ["T0_FAST"] and w.answer_calls[0]["model"] == config.SMALL
    assert "Calculator: 17% of 2340 = 397.8" in w.answer_calls[0]["messages"][-1]["content"]


def test_word_problem_calc_stays_t1(monkeypatch):
    w = World(monkeypatch, est(complexity=0.27, tool="calc"), [answer_with(0.99, "$30")])
    t = router.run("A shirt costs $40 and is discounted by 25 percent. What is the sale price?")
    assert t.tiers_tried == ["T1_STANDARD"] and w.answer_calls[0]["model"] == config.LARGE


def test_hedging_at_t1_escalates(monkeypatch):
    World(monkeypatch, est(complexity=0.4), [answer_with(0.95, "It depends on many factors."),
                                             answer_with(0.95, "Clear answer.")],
          verdicts=[{"score": 0.9, "feedback": ""}])
    t = router.run("q")
    assert t.tiers_tried == ["T1_STANDARD", "T2_CRITICAL"] and t.answer == "Clear answer."


# --- Baseline ---------------------------------------------------------------------

def test_run_fixed_is_large_medium_plus_retrieval(monkeypatch):
    w = World(monkeypatch, est(), [answer_with(0.2, "fixed answer")])
    t = baseline.run_fixed("What is the capital of France?")
    assert w.estimate_calls == 0                    # no estimator
    assert t.tiers_tried == ["FIXED"] and t.escalations == 0   # no escalation even at 0.2
    assert [n.kind for n in t.nodes] == ["retrieval", "answer"]
    assert w.answer_calls[0]["model"] == "openai/gpt-oss-120b"
    assert w.answer_calls[0]["effort"] == "medium"
    assert t.answer == "fixed answer" and t.confidence == 0.2
    assert w.verify_calls == []


def test_run_fixed_adds_vision_with_image(monkeypatch):
    w = World(monkeypatch, est(), [answer_with(0.9)])
    t = baseline.run_fixed("total?", image=b"img")
    assert [n.kind for n in t.nodes] == ["vision", "retrieval", "answer"]
    assert w.vision_calls == 1 and w.search_calls == 0
