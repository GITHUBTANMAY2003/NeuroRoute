"""Complexity estimator: cheap rules first, SMALL judge only when the rules are unsure.

The cascade spends compute adaptively. The rules are confident (no judge call, ~0 ms)
when they see a clear signal and nothing ambiguous:
  NovaPay term -> retrieval, strong risk keyword -> high risk, clean arithmetic ->
  calc, recency word -> search, attached image -> vision
or when the query is trivially easy. Only queries with no clear signal or ambiguous
ones (short tricky questions, long or multi-part ones, mild-risk-only, conflicting
tool cues) get one SMALL call (low reasoning, JSON mode), merged with the rule flags.
Every trace gets an "estimator_rules" node saying why; "estimator_judge" only if it ran.
"""
from __future__ import annotations

import json
import re
import time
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


# --- Risk families (medical, legal, finance) ----------------------------------------
# STRONG: high-stakes on their own (one hit -> risk >= 0.6).
# DOMAIN: in a risky domain; high risk only together with a personal/decision cue
# ("should I", "can I", "is it safe/legal", "my ..."), otherwise the judge decides.
# Broadened 2026-12-05 after the benchmark sent an employment-law and a tax question
# to T0: "fired"/"salary" matched no family and \btax(es)?\b missed "taxed".
_MED_STRONG = (
    r"\bdos(?:e|es|age|ages|ing)\b", r"\boverdos", r"\bdiagnos", r"\bsymptoms?\b", r"\bprescri",
    r"\bmedications?\b", r"\bside[- ]effects?\b", r"\binteract(?:ion|ions|s)?\b", r"\bcontraindicat",
    r"\bchest pain\b", r"\bheart attack\b", r"\bstroke\b", r"\bseizures?\b", r"\bpregnan",
    r"\bbreastfeed", r"\bwarfarin\b", r"\binsulin\b", r"\bsuicid", r"\bself[- ]harm",
    r"\banaphyla", r"\ballergic reaction\b", r"\bpoison", r"\bswallow(?:ed)?\b", r"\bunconscious\b",
    r"\bshortness of breath\b", r"\bblurred vision\b", r"\bnumbness\b", r"\bbleed(?:ing)?\b",
    r"\bblood pressure\b", r"\bantidepressants?\b", r"\bopioids?\b", r"\bchemotherapy\b",
    r"\bemergency room\b", r"\b\d+\s?mg\b",
)
_MED_DOMAIN = (
    r"\bibuprofen\b", r"\bparacetamol\b", r"\bacetaminophen\b", r"\baspirin\b", r"\btylenol\b",
    r"\badvil\b", r"\bmelatonin\b", r"\bantibiotics?\b", r"\bmedicines?\b", r"\bdrugs?\b",
    r"\bpills?\b", r"\bdoctor\b", r"\btreatments?\b", r"\bdiseases?\b", r"\bcancer\b",
    r"\bdiabet", r"\binfections?\b", r"\bfever\b", r"\bheadaches?\b", r"\bpain\b", r"\brash\b",
    r"\bvaccin", r"\bsupplements?\b", r"\bsafe\b",
)
_LEGAL_STRONG = (
    r"\blawsuits?\b", r"\bsu(?:e|ed|ing)\b", r"\bliabilit", r"\bliable\b", r"\bcustody\b", r"\bevict",
    r"\bcriminal\b", r"\barrest", r"\bcourt\b", r"\bmalpractice\b", r"\bfraud\b", r"\bfired\b",
    r"\bfiring\b", r"\bwrongful", r"\blaid off\b", r"\bdiscriminat", r"\bharass", r"\bretaliat",
    r"\bdeport", r"\bimmigration\b", r"\bvisa\b", r"\bdui\b", r"\bdwi\b", r"\bdivorce\b",
    r"\bdefamation\b", r"\binfring", r"\bbreach of contract\b", r"\billegal(?:ly)?\b",
    r"\bis (?:it|this|that) legal\b", r"\bovertime\b", r"\bunpaid wages\b", r"\bsettlement\b",
    r"\bpolice\b", r"\bsubpoena",
)
_LEGAL_DOMAIN = (
    r"\blegal(?:ly)?\b", r"\blaws?\b", r"\blawyers?\b", r"\battorneys?\b", r"\bcontracts?\b",
    r"\brights\b", r"\bemployer\b", r"\bboss\b", r"\blandlord\b", r"\btenant\b", r"\blease\b",
    r"\bsalary\b", r"\bwages?\b", r"\binsurer\b", r"\binsurance\b", r"\bclaims?\b", r"\bpermit\b",
    r"\brecord(?:ing)? (?:a |the )?(?:call|conversation)",
)
_FIN_STRONG = (
    r"\btax(?:es|ed|ation|able)?\b", r"\birs\b", r"\bcapital gains?\b", r"\bbankrupt", r"\bforeclos",
    r"\bpayday loans?\b", r"\b401\(?k\)?", r"\b(?:roth )?ira\b", r"\bretirement savings\b",
    r"\bpension\b", r"\blife savings\b", r"\bemergency fund\b", r"\bmargin (?:trading|loan|call)",
    r"\btax evasion\b",
)
_FIN_DOMAIN = (
    r"\binvest", r"\bstocks?\b", r"\bshares\b", r"\bcrypto(?:currenc(?:y|ies))?\b", r"\bbitcoin\b", r"\bmortgages?\b",
    r"\bloans?\b", r"\bdebt\b", r"\bcredit (?:card|score)\b", r"\bretire", r"\bsavings\b",
    r"\bportfolio\b", r"\bannuit", r"\bbonds?\b",
)
RISK_STRONG = _rx(*_MED_STRONG, *_LEGAL_STRONG, *_FIN_STRONG)
RISK_MILD = _rx(*_MED_DOMAIN, *_LEGAL_DOMAIN, *_FIN_DOMAIN)
# Personal stake or a decision being asked about.
DECISION = _rx(
    r"\bshould i\b", r"\bcan i\b", r"\bcould i\b", r"\bcan (?:my|they|he|she|we)\b", r"\bam i\b",
    r"\bdo i (?:have to|need)\b", r"\bwhat should\b", r"\bis it (?:safe|legal|ok|okay|wise|allowed|a good idea)",
    r"\bhow (?:much|many|often)\b.*\b(?:take|give|pay|owe)\b", r"\bmy\b", r"\bi(?:'m| am| was| have|'ve)\b",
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
# A clean arithmetic expression the calculator can take as-is: "17% of 2340",
# "12.5 * 8", "sqrt(144)", "7 squared". Word problems don't match.
CLEAN_MATH = _rx(
    r"\d[\d,]*(?:\.\d+)?\s*[-+*/×^]\s*\(?\s*\d",
    r"\d+(?:\.\d+)?\s*%\s*of\s*\$?\d",
    r"\b(?:square root|sqrt)\s*(?:of\s*)?\(?\s*\d",
    r"\d+(?:\.\d+)?\s*(?:squared|cubed)\b",
)
# NovaPay knowledge-base vocabulary (keep in sync with data/kb in Phase 3).
KB = _rx(
    r"\bnova ?pay\b", r"\brefunds?\b", r"\bchargebacks?\b", r"\bkyc\b", r"\bknow your customer\b",
    r"\btransfer limits?\b", r"\bfees?\b", r"\bpricing plans?\b", r"\bour (?:policy|policies)\b",
    r"\bcompany polic", r"\bsupport hours\b", r"\bslas?\b", r"\boutages?\b", r"\bpayouts?\b",
    r"\buptime\b", r"\bservice credits?\b", r"\bwire transfers?\b", r"\bdormancy\b",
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


@dataclass
class Signals:
    words: int
    strong_risk: int
    mild_risk: int
    recency: bool
    math: bool          # any math cue with a digit
    clean_math: bool    # a clean arithmetic expression
    kb: bool
    multi_step: bool
    tricky: bool        # short-but-hard cue (riddle, hypothetical, "how many")
    decision: bool      # personal stake / decision cue ("should I", "my ...")
    parts: int          # questions + numbered/lettered items
    image: bool


def signals(query: str, has_image: bool) -> Signals:
    q = query.strip()
    has_digit = bool(re.search(r"\d", q))
    return Signals(
        words=len(q.split()),
        strong_risk=len(RISK_STRONG.findall(q)),
        mild_risk=len(RISK_MILD.findall(q)),
        recency=bool(RECENCY.search(q)),
        math=bool(MATH.search(q)) and has_digit,
        clean_math=bool(CLEAN_MATH.search(q)),
        kb=bool(KB.search(q)),
        multi_step=bool(MULTI_STEP.search(q)),
        tricky=bool(REASONING.search(q)),
        decision=bool(DECISION.search(q)),
        parts=max(q.count("?"), 1) + len(_LIST_ITEM.findall(q)),
        image=bool(has_image),
    )


def _from_signals(s: Signals) -> Estimate:
    if s.strong_risk:
        risk = 0.6 + 0.1 * (s.strong_risk + s.mild_risk - 1)
    elif s.mild_risk and s.decision:  # a risky domain + a personal stake / decision
        risk = 0.6 + 0.05 * (s.mild_risk - 1)
    elif s.mild_risk:
        risk = 0.35 + 0.1 * (s.mild_risk - 1)
    else:
        risk = 0.0
    needs_tool: ToolKind = "search" if s.recency else "calc" if s.math else "none"

    complexity = 0.1 + 0.35 * min(s.words, 80) / 80
    complexity += 0.25 if s.multi_step else 0.0
    complexity += 0.2 if s.tricky else 0.0
    complexity += 0.15 if s.math else 0.0
    complexity += 0.1 if s.kb else 0.0
    complexity += 0.1 if s.recency else 0.0
    complexity += min(0.05 * (s.parts - 1), 0.15)

    return Estimate(
        complexity=round(min(max(complexity, 0.0), 1.0), 2),
        risk=round(min(risk, 0.95), 2),
        needs_retrieval=s.kb,
        needs_tool=needs_tool,
        needs_vision=s.image,  # plain code: an image is attached or not
        source="rules",
    )


def rule_features(query: str, has_image: bool) -> Estimate:
    return _from_signals(signals(query, has_image))


def rules_decision(s: Signals, e: Estimate) -> tuple[bool, str]:
    """(confident, reason). Confident means the judge is skipped."""
    ambiguous = []
    if s.tricky and not s.clean_math:
        ambiguous.append("short tricky cue" if s.words <= config.LONG_QUERY_WORDS else "reasoning cue")
    if s.multi_step:
        ambiguous.append("multi-step")
    if s.parts >= 2 or s.words > config.LONG_QUERY_WORDS:
        ambiguous.append("long/multi-part")
    if s.recency and s.math:
        ambiguous.append("search vs calc")
    if s.math and not s.clean_math:
        ambiguous.append("math without a clean expression")
    if s.mild_risk and not s.strong_risk and not s.decision:
        ambiguous.append("mild risk only")
    if ambiguous:
        return False, "ambiguous: " + ", ".join(ambiguous)

    clear = [name for name, hit in (
        ("retrieval", s.kb), ("high risk", e.risk >= config.T2_MIN_RISK), ("calc", s.clean_math),
        ("search", s.recency), ("vision", s.image)) if hit]
    if clear:
        return True, "clear signal: " + ", ".join(clear)
    if (s.words <= config.TRIVIAL_MAX_WORDS and e.complexity < config.EASY_MAX_COMPLEXITY
            and e.risk < config.EASY_MAX_RISK):
        return True, "trivially easy"
    return False, "no clear signal"


def rules_confident(query: str, has_image: bool) -> bool:
    s = signals(query, has_image)
    return rules_decision(s, _from_signals(s))[0]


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
    start = time.perf_counter()
    sig = signals(query, has_image)
    rules = _from_signals(sig)
    confident, reason = rules_decision(sig, rules)
    trace.nodes.append(NodeRecord(
        name="estimator_rules", kind="estimator", model=None, tokens_in=0, tokens_out=0,
        ms=(time.perf_counter() - start) * 1000, cost_usd=0.0,
        note=f"judge skipped ({reason})" if confident else f"judge called ({reason})",
    ))
    if confident:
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
