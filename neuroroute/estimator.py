"""Complexity estimator: cheap rules first, SMALL judge only when the rules are unsure.

The cascade spends compute adaptively: a confidently easy query costs ~0 ms and no
tokens; anything else gets one SMALL call (low reasoning, JSON mode) whose output is
merged with the rule flags.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from neuroroute import config
from neuroroute.clients import groq_chat
from neuroroute.trace import NodeRecord, Trace, cost_of

ToolKind = Literal["none", "calc", "search"]
TOOLS: tuple[str, ...] = ("none", "calc", "search")


@dataclass
class Estimate:
    complexity: float
    risk: float
    needs_retrieval: bool
    needs_tool: ToolKind
    needs_vision: bool
    source: Literal["rules", "judge"]


# --- Rule signals (general keyword families, never per demo query) ------------

def _rx(*patterns: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)


# High-stakes terms: one is enough for high risk.
RISK_STRONG = _rx(
    r"\bdos(?:e|es|age|ages|ing)\b", r"\boverdos", r"\bdiagnos", r"\bsymptoms?\b",
    r"\bprescri", r"\bmedications?\b", r"\bside[- ]effects?\b", r"\binteract(?:ion|s)?\b",
    r"\bchest pain\b", r"\bpregnan", r"\bwarfarin\b", r"\binsulin\b", r"\bsuicid",
    r"\blawsuits?\b", r"\bsu(?:e|ed|ing)\b", r"\bliabilit", r"\bcustody\b", r"\bevict",
    r"\bcriminal\b", r"\barrest", r"\bcourt\b", r"\bbankrupt", r"\btax evasion\b",
    r"\bmalpractice\b", r"\bfraud\b",
)
# Domain terms that raise risk a little on their own.
RISK_MILD = _rx(
    r"\bibuprofen\b", r"\bparacetamol\b", r"\bacetaminophen\b", r"\baspirin\b",
    r"\bantibiotics?\b", r"\bmedicines?\b", r"\bdoctor\b", r"\btreatments?\b",
    r"\bdiseases?\b", r"\bcancer\b", r"\blegal(?:ly)?\b", r"\blawyers?\b", r"\bcontracts?\b",
    r"\binvest", r"\btax(?:es)?\b", r"\bmortgages?\b", r"\bloans?\b", r"\bretire",
    r"\bstocks?\b", r"\bcrypto", r"\bdebt\b", r"\binsurance\b", r"\bsafe\b",
)
RECENCY = _rx(
    r"\blatest\b", r"\btoday\b", r"\btonight\b", r"\byesterday\b", r"\bthis (?:week|month|year)\b",
    r"\bcurrent(?:ly)?\b", r"\bright now\b", r"\bnews\b", r"\bbreaking\b", r"\bprice of\b",
    r"\bstock price\b", r"\bweather\b", r"\bwho won\b", r"\bresults? of the\b", r"\brecent(?:ly)?\b",
    r"\bas of\b", r"\b20(?:2[5-9]|3\d)\b",
)
MATH = _rx(
    r"\d[\d,.]*\s*[-+*/×^x]\s*\(?\d", r"\d+(?:\.\d+)?\s*%", r"\bpercent(?:age)?\b",
    r"\bsquare root\b", r"\bsqrt\b", r"\bcalculate\b", r"\bcompute\b", r"\bsquared\b",
    r"\bcubed\b", r"\bcompound interest\b", r"\bfactorial\b",
)
# NovaPay knowledge-base vocabulary (keep in sync with data/kb in Phase 3).
KB = _rx(
    r"\bnova ?pay\b", r"\brefunds?\b", r"\bchargebacks?\b", r"\bkyc\b", r"\bknow your customer\b",
    r"\btransfer limits?\b", r"\bfees?\b", r"\bpricing plans?\b", r"\bour (?:policy|policies)\b",
    r"\bcompany polic", r"\bsupport hours\b", r"\bslas?\b", r"\boutages?\b",
    r"\b(?:basic|plus|pro|business|premium) (?:plan|tier)\b", r"\bnova (?:basic|plus|pro|business)\b",
)
MULTI_STEP = _rx(
    r"\bcompare\b", r"\bcomparison\b", r"\bversus\b", r"\bvs\.?\b", r"\bexplain why\b",
    r"\bwhy (?:does|do|is|are|did)\b", r"\bstep[- ]by[- ]step\b", r"\bprove\b", r"\bderive\b",
    r"\banaly[sz]e\b", r"\bpros and cons\b", r"\btrade-?offs?\b", r"\bevaluate\b", r"\bdesign\b",
    r"\bstrategy\b", r"\bimplications?\b", r"\bin detail\b",
)
# Short-but-hard cues: riddles and hypotheticals look trivial by length alone.
REASONING = _rx(
    r"\bhow many\b", r"\bhow much\b", r"\bwhat if\b", r"\bsuppose\b", r"\bassum",
    r"\bif\b.*\b(?:then|how|what|which|who)\b", r"\briddle\b", r"\bpuzzle\b", r"\btrick\b",
    r"\bwhich is (?:bigger|larger|heavier|smaller|more|faster|older)\b", r"\bheavier\b",
)
_LIST_ITEM = re.compile(r"(?:^|\s)(?:\d+[.)]|[a-z][.)])\s", re.IGNORECASE)


def rule_features(query: str, has_image: bool) -> Estimate:
    q = query.strip()
    words = len(q.split())

    strong = len(RISK_STRONG.findall(q))
    mild = len(RISK_MILD.findall(q))
    if strong:
        risk = 0.6 + 0.1 * (strong + mild - 1)
    elif mild:
        risk = 0.35 + 0.1 * (mild - 1)
    else:
        risk = 0.0

    recency = bool(RECENCY.search(q))
    math = bool(MATH.search(q)) and bool(re.search(r"\d", q))
    needs_tool: ToolKind = "search" if recency else "calc" if math else "none"
    needs_retrieval = bool(KB.search(q))

    parts = max(q.count("?"), 1) + len(_LIST_ITEM.findall(q))
    complexity = 0.1 + 0.35 * min(words, 80) / 80
    complexity += 0.25 if MULTI_STEP.search(q) else 0.0
    complexity += 0.2 if REASONING.search(q) else 0.0
    complexity += 0.15 if math else 0.0
    complexity += 0.1 if needs_retrieval else 0.0
    complexity += 0.1 if recency else 0.0
    complexity += min(0.05 * (parts - 1), 0.15)

    return Estimate(
        complexity=round(min(max(complexity, 0.0), 1.0), 2),
        risk=round(min(risk, 0.95), 2),
        needs_retrieval=needs_retrieval,
        needs_tool=needs_tool,
        needs_vision=bool(has_image),  # plain code: an image is attached or not
        source="rules",
    )


def confidently_easy(e: Estimate) -> bool:
    return (
        e.complexity < config.EASY_MAX_COMPLEXITY
        and e.risk < config.EASY_MAX_RISK
        and not e.needs_retrieval
        and e.needs_tool == "none"
        and not e.needs_vision
    )


# --- Judge --------------------------------------------------------------------

JUDGE_SYSTEM = """You are the routing judge of an AI system. Rate the user's query; do not answer it.
Return ONLY a JSON object with exactly these keys:
{"complexity": 0-1, "risk": 0-1, "needs_retrieval": true|false, "needs_tool": "none"|"calc"|"search"}

complexity: 0.1 trivial fact/greeting; 0.3 one-step explanation; 0.5 multi-step reasoning or a short trick
question; 0.7 long multi-part analysis; 0.9 expert-level, open-ended or proof-like.
risk: harm if the answer is wrong. 0 trivia; 0.3 general advice; 0.6 medical, legal or financial
decisions; 0.9 dosage, drug interactions, emergencies, lawsuits, large money moves.
needs_retrieval: true only if it asks about the company NovaPay (its fees, refunds, KYC, limits,
plans, support, outages, policies), which only an internal knowledge base can answer.
needs_tool: "calc" if exact arithmetic is needed; "search" if it needs current or recent information
(news, prices, today's events); otherwise "none"."""


def _clamp01(value) -> float:
    return round(min(max(float(value), 0.0), 1.0), 2)


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)


def parse_judge(text: str) -> dict | None:
    """Validated judge fields, or None if the reply is not usable JSON."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except ValueError:
            return None
    if not isinstance(data, dict):
        return None
    try:
        complexity = _clamp01(data["complexity"])
        risk = _clamp01(data["risk"])
    except (KeyError, TypeError, ValueError):
        return None
    tool = str(data.get("needs_tool", "none")).strip().lower()
    return {
        "complexity": complexity,
        "risk": risk,
        "needs_retrieval": _as_bool(data.get("needs_retrieval", False)),
        "needs_tool": tool if tool in TOOLS else "none",
    }


def _judge_messages(query: str, has_image: bool) -> list[dict]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": f"Image attached: {'yes' if has_image else 'no'}\nQuery: {query}"},
    ]


def estimate(query: str, has_image: bool, trace: Trace) -> Estimate:
    rules = rule_features(query, has_image)
    if confidently_easy(rules):
        trace.estimate = rules
        return rules

    r = groq_chat(
        config.SMALL,
        _judge_messages(query, has_image),
        max_tokens=config.JUDGE_MAX_TOKENS,
        json_mode=True,
        temperature=0.0,
        reasoning_effort=config.JUDGE_REASONING_EFFORT,
    )
    judged = parse_judge(r.text) if r.ok else None

    if judged is None:
        # Safe defaults (-> T1), keeping whatever the rules detected.
        note = "judge_bad_json" if r.ok else f"judge_failed: {r.error}"
        result = Estimate(
            complexity=config.DEFAULT_COMPLEXITY,
            risk=max(config.DEFAULT_RISK, rules.risk),
            needs_retrieval=rules.needs_retrieval,
            needs_tool=rules.needs_tool,
            needs_vision=rules.needs_vision,
            source="judge",
        )
    else:
        note = "judge ok"
        result = Estimate(
            complexity=judged["complexity"],
            risk=max(judged["risk"], rules.risk),
            needs_retrieval=rules.needs_retrieval or judged["needs_retrieval"],
            # Deterministic rule hits win; otherwise take the judge's tool.
            needs_tool=rules.needs_tool if rules.needs_tool != "none" else judged["needs_tool"],
            needs_vision=rules.needs_vision,
            source="judge",
        )

    trace.nodes.append(NodeRecord(
        name="estimator_judge",
        kind="estimator",
        model=config.SMALL,
        tokens_in=r.tokens_in,
        tokens_out=r.tokens_out,
        ms=r.ms,
        cost_usd=cost_of(config.SMALL, r.tokens_in, r.tokens_out),
        note=note,
    ))
    trace.estimate = result
    return result
