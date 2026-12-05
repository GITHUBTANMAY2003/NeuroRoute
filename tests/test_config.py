"""Guards for the model roles and tier budgets every later phase relies on."""
from neuroroute import config


def test_model_roles():
    assert config.SMALL == "openai/gpt-oss-20b"
    assert config.LARGE == "openai/gpt-oss-120b"
    assert config.VERIFIER == "qwen/qwen3.8-27b"
    assert config.VISION == "gemini-3.5-flash-lite"


def test_tier_budgets_carry_model_and_effort():
    t0, t1, t2 = (config.TIER_BUDGETS[t] for t in ("T0_FAST", "T1_STANDARD", "T2_CRITICAL"))
    assert (t0["reasoning_effort"], t0["max_tokens"]) == ("low", 256)
    assert t0["model"] in (config.SMALL, config.VERIFIER)  # chosen by the T0 timing test
    assert (t1["model"], t1["reasoning_effort"], t1["max_tokens"]) == (config.LARGE, "low", 512)
    assert (t1["complex_min_complexity"], t1["complex_reasoning_effort"]) == (0.6, "medium")
    assert (t2["model"], t2["reasoning_effort"], t2["max_tokens"]) == (config.LARGE, "medium", 2048)
    assert t2["repair_reasoning_effort"] == "high"
    assert (t0["verify"], t1["verify"], t2["verify"]) == (False, False, True)


def test_evidence_signal_values():
    s = config.EVIDENCE_SIGNALS
    assert (s["retrieval_weak"], s["search_failed"], s["truncated"], s["hedging"]) == (0.5, 0.5, 0.4, 0.6)
    assert config.T2_MIN_RISK == 0.6 and not hasattr(config, "T2_MIN_COMPLEXITY")


def test_verifier_has_thinking_off():
    params = config.MODEL_PARAMS[config.VERIFIER]
    assert params["reasoning_effort"] == "none" and params["reasoning_format"] == "hidden"


def test_grader_is_a_different_family_from_answerers():
    assert config.GRADER == "qwen/qwen3.8-27b"
    assert config.GRADER not in {b["model"] for b in config.TIER_BUDGETS.values()}
    assert config.GRADER != config.BASELINE["model"]


def test_judge_budget():
    assert config.JUDGE_MAX_TOKENS == 300 and config.JUDGE_REASONING_EFFORT == "low"


def test_baseline_is_large_medium_with_retrieval():
    assert config.BASELINE["model"] == config.LARGE
    assert config.BASELINE["reasoning_effort"] == "medium"
    assert config.BASELINE["retrieval"] is True


def test_every_model_has_price_and_limit():
    for model in (*config.GROQ_MODELS, config.VISION):
        assert model in config.PRICES and model in config.RATE_LIMITS
    assert config.PRICES[config.VISION] == (0.30, 2.50)
    for model in config.GROQ_MODELS:
        assert config.FALLBACK[model] in config.GROQ_MODELS and config.FALLBACK[model] != model
