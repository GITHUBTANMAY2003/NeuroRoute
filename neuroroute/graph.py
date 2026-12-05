"""Graph generator: turn an Estimate into a tier and an ordered node list.

Routing comes only from the Estimate (never from the query text) and from the tier
budgets in config: each tier names its answer model, reasoning effort and max tokens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from neuroroute import config
from neuroroute.estimator import Estimate

NodeKind = Literal["vision", "retrieval", "tool", "answer", "verify"]


class Tier(str, Enum):
    T0_FAST = "T0_FAST"
    T1_STANDARD = "T1_STANDARD"
    T2_CRITICAL = "T2_CRITICAL"

    def next(self) -> "Tier | None":
        order = list(Tier)
        i = order.index(self)
        return order[i + 1] if i + 1 < len(order) else None


@dataclass
class Node:
    kind: NodeKind
    model: str | None
    params: dict = field(default_factory=dict)

    def label(self) -> str:
        if self.kind == "answer":
            return f"answer({self.model}, {self.params.get('reasoning_effort')})"
        if self.kind == "tool":
            return f"tool({self.params.get('tool')})"
        return f"{self.kind}({self.model})" if self.model else self.kind


@dataclass
class Graph:
    tier: Tier
    nodes: list[Node]
    budget: dict

    def labels(self) -> list[str]:
        return [n.label() for n in self.nodes]


def choose_tier(e: Estimate, calc_ready: bool = False) -> Tier:
    """T2 only for risk; complex but low-risk questions go to T1 (with more reasoning).

    Cheaper when a tool or the KB does the work:
    - calc_ready (the calculator can evaluate a clean expression from the question) and
      nothing else needed -> T0: the small model only phrases the computed number.
    - a low-complexity KB question with no tool -> T0 + retrieval; if retrieval turns out
      weak, the router escalates the evidence (wider retrieval), not the tier.
    """
    if e.risk >= config.T2_MIN_RISK:
        return Tier.T2_CRITICAL
    simple = e.complexity < config.T1_MIN_COMPLEXITY
    if (calc_ready and e.needs_tool == "calc" and not e.needs_retrieval
            and e.complexity < config.T0_CALC_MAX_COMPLEXITY):
        return Tier.T0_FAST
    if e.needs_retrieval and e.needs_tool == "none" and simple:
        return Tier.T0_FAST
    if not simple or e.needs_retrieval or e.needs_tool != "none":
        return Tier.T1_STANDARD
    return Tier.T0_FAST


def build_graph(e: Estimate, tier: Tier | None = None) -> Graph:
    """[vision] -> [retrieval] -> [tool] -> answer(budget model/effort) -> [verify if T2]."""
    tier = Tier(tier) if tier is not None else choose_tier(e)
    budget = dict(config.TIER_BUDGETS[tier.value])

    nodes: list[Node] = []
    if e.needs_vision:
        nodes.append(Node("vision", config.VISION, {"max_tokens": config.VISION_MAX_TOKENS}))
    if e.needs_retrieval:
        nodes.append(Node("retrieval", None, {"k": config.RETRIEVAL_K}))
    if e.needs_tool != "none":
        nodes.append(Node("tool", None, {"tool": e.needs_tool}))
    effort, max_tokens = budget["reasoning_effort"], budget["max_tokens"]
    if "complex_min_complexity" in budget and e.complexity >= budget["complex_min_complexity"]:
        effort = budget["complex_reasoning_effort"]
        max_tokens = budget.get("complex_max_tokens", max_tokens)
    nodes.append(Node("answer", budget["model"], {"reasoning_effort": effort, "max_tokens": max_tokens}))
    if budget.get("verify"):
        nodes.append(Node("verify", config.VERIFIER, {}))
    return Graph(tier=tier, nodes=nodes, budget=budget)
