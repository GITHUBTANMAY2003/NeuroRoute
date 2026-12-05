from neuroroute import config
from neuroroute.trace import NodeRecord, Trace, cost_of


def test_cost_of_known_model():
    assert cost_of(config.SMALL, 1_000_000, 0) == config.PRICES[config.SMALL][0]


def test_cost_of_output_tokens():
    assert cost_of(config.LARGE, 0, 1_000_000) == config.PRICES[config.LARGE][1]


def test_cost_of_unknown_model_is_zero():
    assert cost_of("no/such-model", 5_000, 5_000) == 0.0


def test_trace_totals():
    t = Trace(query="q", has_image=False)
    t.nodes.append(NodeRecord("a", "answer", config.SMALL, 10, 5, 100.0, 0.01))
    t.nodes.append(NodeRecord("b", "verify", config.VERIFIER, 10, 5, 50.0, 0.02))
    assert t.total_ms == 150
    assert t.total_cost == 0.03


def test_trace_to_dict():
    t = Trace(query="q", has_image=True, tiers_tried=["T0_FAST"], answer="a")
    t.nodes.append(NodeRecord("a", "answer", config.SMALL, 1, 2, 3.0, 0.0, note="x"))
    d = t.to_dict()
    assert d["nodes"][0]["note"] == "x"
    assert d["tiers_tried"] == ["T0_FAST"]
    assert d["total_ms"] == 3.0 and d["has_image"] is True
