"""Per-request trace: NodeRecord per executed node, totals, cost calculation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

from neuroroute import config


def cost_of(model: str, tokens_in: int, tokens_out: int) -> float:
    """Equivalent USD cost from the per-1M price table; unknown model -> 0.0."""
    price = config.PRICES.get(model)
    if price is None:
        return 0.0
    price_in, price_out = price
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


@dataclass
class NodeRecord:
    name: str
    kind: str
    model: str | None
    tokens_in: int
    tokens_out: int
    ms: float
    cost_usd: float
    note: str = ""


@dataclass
class Trace:
    query: str
    has_image: bool
    estimate: Any = None  # Estimate | None (defined in estimator.py, Phase 2)
    tiers_tried: list[str] = field(default_factory=list)
    nodes: list[NodeRecord] = field(default_factory=list)
    confidence: float = 0.0
    escalations: int = 0
    answer: str = ""
    stop_reason: str = ""  # why the router stopped (confident, cap, latency, ...)
    confidence_source: str = ""  # signal that set the final confidence (self, verifier, retrieval_weak, ...)
    confidence_signals: dict = field(default_factory=dict)  # every signal that fired, with its value
    escalation_types: list[str] = field(default_factory=list)  # one per escalation: "evidence" or "tier"

    @property
    def total_ms(self) -> float:
        return round(sum(n.ms for n in self.nodes), 6)

    @property
    def total_cost(self) -> float:
        return round(sum(n.cost_usd for n in self.nodes), 10)

    @property
    def judge_ran(self) -> bool:
        """True if the estimator called the LLM judge (for the judge call rate)."""
        return any(n.name == "estimator_judge" for n in self.nodes)

    def to_dict(self) -> dict:
        estimate = self.estimate
        if is_dataclass(estimate):
            estimate = asdict(estimate)
        return {
            "query": self.query,
            "has_image": self.has_image,
            "estimate": estimate,
            "tiers_tried": list(self.tiers_tried),
            "nodes": [asdict(n) for n in self.nodes],
            "confidence": self.confidence,
            "escalations": self.escalations,
            "answer": self.answer,
            "stop_reason": self.stop_reason,
            "confidence_source": self.confidence_source,
            "confidence_signals": dict(self.confidence_signals),
            "escalation_types": list(self.escalation_types),
            "judge_ran": self.judge_ran,
            "total_ms": self.total_ms,
            "total_cost": self.total_cost,
        }
