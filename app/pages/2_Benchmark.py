"""NeuroRoute — Benchmark page. Reads benchmark/results/ only; never runs the benchmark."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

st.set_page_config(page_title="NeuroRoute · Benchmark", page_icon="🧭", layout="wide")

from benchmark.run_benchmark import load_results, summarize  # noqa: E402
from ui_common import apply_style, section_title, sidebar_common  # noqa: E402
from viz import (  # noqa: E402
    INK_2, accuracy_by_category, escalated_rows, latency_bars, savings_pct, system_bar, tier_distribution,
    tier_name,
)

RESULTS = ROOT / "benchmark" / "results"
DATASET_SIZE = sum(1 for line in (ROOT / "benchmark" / "dataset.jsonl").read_text().splitlines() if line.strip())
LABEL = {"neuroroute": "NeuroRoute", "fixed": "Fixed"}

apply_style()
sidebar_common()
with st.sidebar:
    folders = [RESULTS] + sorted(p for p in RESULTS.iterdir() if p.is_dir() and (p / "results.jsonl").exists()) \
        if RESULTS.exists() else [RESULTS]
    chosen = st.selectbox("Results folder", folders, format_func=lambda p: str(p.relative_to(ROOT)),
                          help="benchmark/results is the full run; dryrun holds the --limit 5 check.")
    RESULTS = chosen
    auto = st.toggle("Auto-refresh every 10 s", value=False,
                     help="Re-reads results.jsonl while a benchmark run is still writing to it.")

st.markdown(
    "<div class='nr-hero'><div class='nr-title'>Benchmark</div>"
    "<div class='nr-sub'>NeuroRoute vs a fixed pipeline (always gpt-oss-120b at medium reasoning + retrieval) "
    "on 50 labelled questions, graded by qwen3.8-27b — a different model family from the answerers.</div></div>",
    unsafe_allow_html=True)


def body() -> None:
    results = load_results(RESULTS / "results.jsonl")
    if not results:
        st.info("No results yet. Run the benchmark in a terminal (the UI never starts it):")
        st.code("cd /Users/apple/NeuroRoute && .venv/bin/python benchmark/run_benchmark.py --system both",
                language="bash")
        return

    summary = summarize(results)  # recomputed live, so a run in progress shows up
    systems = {LABEL[k]: v for k, v in summary["systems"].items()}
    comp = summary.get("comparison_on_common_ids")
    saved = RESULTS / "summary.json"
    written = json.loads(saved.read_text()).get("generated") if saved.exists() else None

    progress = " · ".join(f"{name}: {s['n']}/{DATASET_SIZE}" for name, s in systems.items())
    done = all(s["n"] >= DATASET_SIZE for s in systems.values()) and len(systems) == 2
    status = "complete" if done else "in progress"
    st.caption(f"Results {status} — {progress}"
               + (f" · summary.json last written {written}" if written else "")
               + " · metrics recomputed live from results.jsonl")

    # --- KPI tiles (on questions both systems answered) ---
    k1, k2, k3, k4, k5 = st.columns(5)
    if comp:
        nr, fx = comp["neuroroute"], comp["fixed"]
        k1.metric("Cost saved", f"{comp['cost_saved_pct']:+.0f}%",
                  help=f"NeuroRoute ${nr['total_cost']:.5f} vs fixed ${fx['total_cost']:.5f} on {comp['n']} questions")
        k2.metric("Latency saved (avg)", f"{comp['latency_saved_pct']:+.0f}%",
                  help=f"NeuroRoute {nr['avg_ms']:,.0f} ms vs fixed {fx['avg_ms']:,.0f} ms average")
        k3.metric("Accuracy · NeuroRoute", f"{100 * nr['accuracy']:.0f}%")
        k4.metric("Accuracy · Fixed", f"{100 * fx['accuracy']:.0f}%",
                  help=f"NeuroRoute minus fixed: {comp['accuracy_delta_pts']:+.0f} percentage points")
    else:
        k1.metric("Cost saved", "–", help="Needs both systems on the same questions")
        k2.metric("Latency saved (avg)", "–")
        for col, name in ((k3, "NeuroRoute"), (k4, "Fixed")):
            s = systems.get(name)
            col.metric(f"Accuracy · {name}", f"{100 * s['accuracy']:.0f}%" if s else "–")
    nr_all = systems.get("NeuroRoute")
    k5.metric("Judge call rate", f"{100 * nr_all['judge_call_rate']:.0f}%" if nr_all else "–",
              help="Share of questions where the estimator needed the LLM judge (the rest: rules only)")
    if comp:
        st.caption(f"Savings and accuracy above compare the {comp['n']} questions both systems have answered.")

    # --- Charts ---
    section_title("Cost and latency")
    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.plotly_chart(system_bar({n: s["total_cost"] for n, s in systems.items()},
                                   "Total equivalent cost", "${:.5f}", "USD"),
                        use_container_width=True, config={"displayModeBar": False})
    with c2, st.container(border=True):
        st.plotly_chart(latency_bars(systems), use_container_width=True, config={"displayModeBar": False})

    section_title("Accuracy")
    with st.container(border=True):
        st.plotly_chart(accuracy_by_category(systems), use_container_width=True, config={"displayModeBar": False})

    section_title("Routing")
    r1, r2 = st.columns([1.2, 1], gap="large")
    with r1, st.container(border=True):
        if nr_all:
            st.plotly_chart(tier_distribution(nr_all["tier_distribution"]), use_container_width=True,
                            config={"displayModeBar": False})
        else:
            st.caption("No NeuroRoute rows yet.")
    with r2, st.container(border=True):
        if nr_all:
            st.markdown("**Routing facts**")
            a, b = st.columns(2)
            a.metric("Questions escalated", f"{nr_all['queries_escalated']}/{nr_all['n']}")
            b.metric("Total escalations", nr_all["escalations"])
            a.metric("Judge call rate", f"{100 * nr_all['judge_call_rate']:.0f}%")
            b.metric("Grading errors", sum(s["grade_errors"] for s in systems.values()))
            by_type = nr_all.get("escalations_by_type", {})
            if by_type:
                st.caption("Escalations by type: " + ", ".join(
                    f"{k} {v}" for k, v in sorted(by_type.items())) +
                    " (evidence = wider retrieval / backup search at the same tier; tier = bigger model)")
            src = nr_all.get("confidence_sources", {})
            st.caption("Final confidence set by: " + ", ".join(f"{k} {v}" for k, v in sorted(
                src.items(), key=lambda kv: -kv[1])))

    section_title("Escalated questions")
    rows = escalated_rows(results)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                     column_config={"question": st.column_config.TextColumn(width="large"),
                                    "why escalated": st.column_config.TextColumn(width="large")})
    else:
        st.markdown(f"<span style='color:{INK_2}'>No question has escalated yet.</span>", unsafe_allow_html=True)

    with st.expander("Table view: every metric per system"):
        keys = ["n", "accuracy", "avg_ms", "p95_ms", "total_cost", "avg_cost", "escalations",
                "queries_escalated", "judge_call_rate", "grade_errors"]
        st.dataframe(pd.DataFrame({n: {k: s[k] for k in keys} for n, s in systems.items()}),
                     use_container_width=True)
        cats = sorted({c for s in systems.values() for c in s["accuracy_by_category"]})
        st.dataframe(pd.DataFrame({
            n: {c: (f"{s['accuracy_by_category'][c]['correct']}/{s['accuracy_by_category'][c]['n']}"
                    if c in s["accuracy_by_category"] else "–") for c in cats}
            for n, s in systems.items()}), use_container_width=True)

    with st.expander("Every result"):
        st.dataframe(pd.DataFrame([{
            "id": r["id"], "system": LABEL[r["system"]], "category": r["category"],
            "path": " → ".join(tier_name(x) for x in r["trace"]["tiers_tried"]),
            "ms": round(r["trace"]["total_ms"]), "cost $": r["trace"]["total_cost"],
            "confidence": r["trace"]["confidence"], "set by": r["trace"].get("confidence_source", ""),
            "correct": r.get("correct"), "grader": r.get("grade_reason", ""),
        } for r in results]), hide_index=True, use_container_width=True,
            column_config={"cost $": st.column_config.NumberColumn(format="$%.6f")})


if auto:
    st.fragment(run_every="10s")(body)()
else:
    body()
    st.button("Refresh")
