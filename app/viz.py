"""Pure helpers for the Streamlit UI: pipeline diagram (DOT), confidence bar, savings,
benchmark tables and Plotly figures. No Streamlit imports, so they're unit-testable.

Colours follow the dataviz reference palette (validated): categorical slots in fixed
order, blue ordinal ramp for tiers, reserved status colours with icon + label.
"""
from __future__ import annotations

import html
import re

# --- Palette ------------------------------------------------------------------

INK, INK_2 = "#191919", "#666666"
GRID, AXIS, BORDER = "#e7e7e7", "#c2c2c2", "#e3e5e8"
NEUTRAL = "#8a8f98"
SYSTEM_COLORS = {"NeuroRoute": "#257de0", "Fixed": "#f47230"}   # slots 1, 2
NODE_COLORS = {                                                  # slots 1-5, fixed order
    "retrieval": "#257de0", "tool": "#f47230", "answer": "#00b894", "verify": "#f2a600", "vision": "#ee7fac",
    "estimator": NEUTRAL, "confidence": NEUTRAL,
}
TIER_COLORS = {"T0_FAST": "#84b9f3", "T1_STANDARD": "#257de0", "T2_CRITICAL": "#0f4a96", "FIXED": NEUTRAL}
TIER_NAMES = {"T0_FAST": "T0 Fast", "T1_STANDARD": "T1 Standard", "T2_CRITICAL": "T2 Critical", "FIXED": "Fixed"}
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def short_model(model: str | None) -> str:
    if not model:
        return ""
    return model.split("/", 1)[-1]


def tier_name(tier: str) -> str:
    return TIER_NAMES.get(tier, tier)


# --- Trace helpers --------------------------------------------------------------

def rules_note(trace: dict) -> str:
    return next((n["note"] for n in trace["nodes"] if n["name"] == "estimator_rules"), "")


def escalation_steps(trace: dict) -> list[str]:
    """Human-readable reasons for each escalation, in order."""
    return [n["note"] for n in trace["nodes"] if n["kind"] == "confidence" and "escalat" in n["note"]]


def savings_pct(ours: float, theirs: float) -> float | None:
    """Percent saved vs the baseline (positive = cheaper/faster); None if no baseline."""
    if not theirs:
        return None
    return round(100 * (1 - ours / theirs), 1)


def node_rows(trace: dict) -> list[dict]:
    return [{
        "step": i + 1, "node": n["name"], "kind": n["kind"], "model": short_model(n["model"]) or "-",
        "tokens in": n["tokens_in"], "tokens out": n["tokens_out"], "ms": round(n["ms"]),
        "cost $": round(n["cost_usd"], 6), "note": n["note"],
    } for i, n in enumerate(trace["nodes"])]


# --- Pipeline diagram (Graphviz DOT, left to right, one cluster per tier) -------

def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


NODE_TITLES = {
    "estimator_rules": "rules", "estimator_judge": "LLM judge", "answer_repair": "repair (high)",
    "verify_repair": "re-verify", "tool:calc": "calculator", "tool:search": "web search",
}


def _node_label(n: dict) -> str:
    title = NODE_TITLES.get(n["name"], n["name"].replace("_", " "))
    lines = [f"<B>{_esc(title)}</B>"]
    if n["note"].startswith("reused from"):
        tier = n["note"].split()[2] if len(n["note"].split()) > 2 else ""
        lines.append(f'<FONT POINT-SIZE="10">↺ reused from {_esc(tier.split("_")[0])}</FONT>')
        return "<" + "<BR/>".join(lines) + ">"
    if n["model"]:
        effort = ""
        if n["kind"] == "answer":
            m = re.search(r"\b(low|medium|high)\b", n["note"])
            effort = f" · {m.group(1)}" if m else ""
        lines.append(f'<FONT POINT-SIZE="10">{_esc(short_model(n["model"]) + effort)}</FONT>')
    cost = f" · ${n['cost_usd']:.5f}" if n["cost_usd"] else ""
    lines.append(f'<FONT POINT-SIZE="10">{n["ms"]:.0f} ms{cost}</FONT>')
    if "_failed" in n["note"] or n["note"].startswith("calc_skipped"):
        lines.append(f'<FONT POINT-SIZE="9" COLOR="{CRITICAL}">{_esc(n["note"].split(":")[0])}</FONT>')
    return "<" + "<BR/>".join(lines) + ">"


def _confidence_label(note: str) -> tuple[str, str]:
    scores = re.findall(r"([\d.]+) set by (\w+)", note)
    m = scores[-1] if scores else None  # after a repair, the last score is the final one
    score = f"{m[0]} · {m[1]}" if m else ""
    if "evidence escalation" in note:
        return f"<<B>↻ get more evidence</B><BR/><FONT POINT-SIZE='10'>{_esc(score)}</FONT>>", CRITICAL
    if "escalate" in note:
        return f"<<B>✕ escalate tier</B><BR/><FONT POINT-SIZE='10'>{_esc(score)}</FONT>>", CRITICAL
    if note.startswith("confident"):
        return f"<<B>✓ confident</B><BR/><FONT POINT-SIZE='10'>{_esc(score)}</FONT>>", GOOD
    return f"<<B>■ stop</B><BR/><FONT POINT-SIZE='10'>{_esc(score)}</FONT>>", INK_2


def pipeline_dot(trace: dict) -> str:
    """Left-to-right DOT graph: estimator, then one cluster per tier attempt."""
    nodes = trace["nodes"]
    tiers = list(trace.get("tiers_tried") or [])
    groups: list[tuple[str, list[int]]] = [("Estimator", [])]
    attempt = 0
    for i, n in enumerate(nodes):
        if n["kind"] == "estimator":
            groups[0][1].append(i)
            continue
        if len(groups) == 1 or groups[-1][0] == "_closed":
            label = tier_name(tiers[attempt]) if attempt < len(tiers) else "Run"
            if attempt > 0 and attempt < len(tiers) and tiers[attempt] == tiers[attempt - 1]:
                label += " · with more evidence"
            if groups[-1][0] == "_closed":
                groups.pop()
            groups.append((label, []))
            attempt += 1
        groups[-1][1].append(i)
        if n["kind"] == "confidence":
            groups.append(("_closed", []))
    groups = [g for g in groups if g[1]]

    # Each tier attempt is one left-to-right row (rank=same); rows stack downwards, so a
    # long escalation path stays readable instead of shrinking into one long line.
    out = [
        "digraph G {",
        '  rankdir=TB; newrank=true; bgcolor="transparent"; pad=0.1; nodesep=0.22; ranksep=0.4;',
        f'  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="{AXIS}", '
        f'penwidth=1.2, margin="0.1,0.05"];',
        f'  edge [color="{AXIS}", arrowsize=0.6, penwidth=1.2];',
    ]
    for gi, (label, idxs) in enumerate(groups):
        out.append(f"  subgraph cluster_{gi} {{")
        out.append(f'    label="{_esc(label)}"; labeljust=l; fontname="Helvetica"; fontsize=11; '
                   f'fontcolor="{INK_2}"; style="rounded,dashed"; color="{BORDER}";')
        for i in idxs:
            n = nodes[i]
            if n["kind"] == "confidence":
                lab, col = _confidence_label(n["note"])
                out.append(f'    n{i} [label={lab}, shape=box, style="rounded,filled", fillcolor="#ffffff", '
                           f'color="{col}", fontcolor="{INK}"];')
                continue
            col = NODE_COLORS.get(n["kind"], NEUTRAL)
            style = "rounded,filled,dashed" if n["note"].startswith("reused from") else "rounded,filled"
            out.append(f'    n{i} [label={_node_label(n)}, fillcolor="{col}22", color="{col}", '
                       f'style="{style}", fontcolor="{INK}"];')
        out.append("    { rank=same; " + " ".join(f"n{i};" for i in idxs) + " }")
        out.append("  }")
    order = [i for _, idxs in groups for i in idxs]
    for a, b in zip(order, order[1:]):
        attrs = ""
        if nodes[a]["kind"] == "confidence" and "escalat" in nodes[a]["note"]:
            word = "more evidence" if "evidence escalation" in nodes[a]["note"] else "escalate"
            attrs = (f' [label=" {word}", fontname="Helvetica", fontsize=10, fontcolor="{CRITICAL}", '
                     f'color="{CRITICAL}", style=dashed]')
        out.append(f"  n{a} -> n{b}{attrs};")
    out.append("}")
    return "\n".join(out)


# --- Confidence bar (HTML) --------------------------------------------------------

def confidence_bar_html(conf: float, threshold: float | None, source: str, signals: dict) -> str:
    passed = threshold is None or conf >= threshold
    color = GOOD if passed else CRITICAL
    icon = "✓" if passed else "✕"
    status = ("above threshold" if passed else "below threshold") if threshold is not None else "no escalation"
    marker = (f'<div style="position:absolute;left:{threshold * 100:.1f}%;top:-4px;bottom:-4px;width:2px;'
              f'background:{INK};border-radius:1px" title="threshold {threshold:.2f}"></div>'
              if threshold is not None else "")
    chips = "".join(
        f'<span style="display:inline-block;margin:6px 6px 0 0;padding:2px 9px;border-radius:999px;'
        f'font-size:12px;border:1px solid {INK if k == source else BORDER};'
        f'font-weight:{600 if k == source else 400};color:{INK}">{_esc(k)} {v:.2f}</span>'
        for k, v in sorted(signals.items(), key=lambda kv: kv[1]))
    thr = f" · threshold {threshold:.2f}" if threshold is not None else ""
    return f"""
<div style="font-family:{FONT};color:{INK}">
  <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px">
    <div><span style="font-size:26px;font-weight:600">{conf:.2f}</span>
      <span style="color:{INK_2};font-size:13px"> set by <b style="color:{INK}">{_esc(source or '-')}</b>{thr}</span></div>
    <div style="font-size:13px;color:{INK}"><span style="color:{color};font-weight:700">{icon}</span> {status}</div>
  </div>
  <div style="position:relative;height:10px;background:#eef0f3;border-radius:5px">
    <div style="width:{max(conf, 0.01) * 100:.1f}%;height:10px;background:{color};border-radius:5px"></div>
    {marker}
  </div>
  <div style="margin-top:4px">{chips}</div>
</div>"""


# --- Benchmark tables + figures -----------------------------------------------------

def escalated_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        t = r["trace"]
        if r["system"] != "neuroroute" or not t.get("escalations"):
            continue
        reasons = [n["note"] for n in t["nodes"] if n["kind"] == "confidence" and "escalat" in n["note"]]
        rows.append({
            "id": r["id"], "category": r["category"], "question": r["query"],
            "type": ", ".join(t.get("escalation_types") or ["tier"] * t["escalations"]),
            "path": " → ".join(tier_name(x) for x in t["tiers_tried"]),
            "why escalated": " | ".join(reasons), "final confidence": t["confidence"],
            "set by": t.get("confidence_source", ""), "stop": t.get("stop_reason", ""),
            "correct": {True: "✓ yes", False: "✕ no", None: "grading error"}[r.get("correct")],
        })
    return rows


def _style(fig, title: str, yaxis_title: str = "", height: int = 320):
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": INK}, "x": 0, "xanchor": "left"},
        font={"family": FONT, "color": INK_2, "size": 12},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=height,
        margin={"l": 10, "r": 10, "t": 48, "b": 10}, bargap=0.35, bargroupgap=0.08,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 1, "xanchor": "right", "title": None,
                "font": {"color": INK_2}},
        hoverlabel={"bgcolor": "#ffffff", "bordercolor": BORDER, "font": {"color": INK, "family": FONT}},
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont={"color": INK_2}, title=None)
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor=AXIS, tickfont={"color": INK_2},
                     title={"text": yaxis_title, "font": {"color": INK_2}})
    fig.update_traces(marker_line_width=0, selector={"type": "bar"})
    try:
        fig.update_traces(marker_cornerradius=4, selector={"type": "bar"})
    except ValueError:  # older plotly
        pass
    return fig


def system_bar(values: dict[str, float], title: str, fmt: str, yaxis_title: str = ""):
    import plotly.graph_objects as go

    names = list(values)
    fig = go.Figure(go.Bar(
        x=names, y=[values[n] for n in names], marker_color=[SYSTEM_COLORS[n] for n in names],
        text=[fmt.format(values[n]) for n in names], textposition="outside", cliponaxis=False,
        textfont={"color": INK}, hovertemplate="%{x}: %{text}<extra></extra>", width=0.45))
    fig.update_yaxes(rangemode="tozero")
    return _style(fig, title, yaxis_title)


def latency_bars(summary_by_system: dict[str, dict]):
    import plotly.graph_objects as go

    fig = go.Figure()
    for name, s in summary_by_system.items():
        vals = [s["avg_ms"], s["p95_ms"]]
        fig.add_bar(name=name, x=["Average", "p95"], y=vals, marker_color=SYSTEM_COLORS[name],
                    text=[f"{v:,.0f} ms" for v in vals], textposition="outside", cliponaxis=False,
                    textfont={"color": INK}, hovertemplate=f"{name} · %{{x}}: %{{y:,.0f}} ms<extra></extra>")
    fig.update_layout(barmode="group")
    return _style(fig, "Latency per question", "ms")


def accuracy_by_category(summary_by_system: dict[str, dict]):
    import plotly.graph_objects as go

    cats = sorted({c for s in summary_by_system.values() for c in s["accuracy_by_category"]})
    fig = go.Figure()
    for name, s in summary_by_system.items():
        acc = s["accuracy_by_category"]
        y = [100 * acc[c]["accuracy"] if c in acc else None for c in cats]
        text = [f"{v:.0f}%" if v is not None else "" for v in y]
        custom = [f"{acc[c]['correct']}/{acc[c]['n']}" if c in acc else "" for c in cats]
        fig.add_bar(name=name, x=[c.replace("_", " ") for c in cats], y=y, marker_color=SYSTEM_COLORS[name],
                    text=text, textposition="outside", cliponaxis=False, textfont={"color": INK, "size": 11},
                    customdata=custom, hovertemplate=f"{name} · %{{x}}: %{{y:.0f}}% (%{{customdata}})<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 115], ticksuffix="%", tickvals=[0, 25, 50, 75, 100])
    return _style(fig, "Accuracy by category", "", height=360)


def tier_distribution(dist: dict[str, int], title: str = "NeuroRoute: final tier per question"):
    import plotly.graph_objects as go

    order = ["T0_FAST", "T1_STANDARD", "T2_CRITICAL"]
    total = sum(dist.values()) or 1
    vals = [dist.get(t, 0) for t in order]
    fig = go.Figure(go.Bar(
        x=[tier_name(t) for t in order], y=vals, marker_color=[TIER_COLORS[t] for t in order],
        text=[f"{v} ({100 * v / total:.0f}%)" for v in vals], textposition="outside", cliponaxis=False,
        textfont={"color": INK}, hovertemplate="%{x}: %{y} questions<extra></extra>", width=0.5))
    fig.update_yaxes(rangemode="tozero", dtick=max(1, round(max(vals + [1]) / 5)))
    return _style(fig, title, "questions")
