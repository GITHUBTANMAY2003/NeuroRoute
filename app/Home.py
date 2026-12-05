"""NeuroRoute — Ask page. Run: streamlit run app/Home.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

st.set_page_config(page_title="NeuroRoute · Ask", page_icon="🧭", layout="wide")

from neuroroute import config  # noqa: E402
from neuroroute.baseline import run_fixed  # noqa: E402
from neuroroute.graph import Tier  # noqa: E402
from neuroroute.router import run, threshold_for, warm_up  # noqa: E402
from ui_common import apply_style, pill, section_title, sidebar_common  # noqa: E402
from viz import (  # noqa: E402
    INK_2, NODE_COLORS, confidence_bar_html, escalation_steps, node_rows, pipeline_dot,
    rules_note, savings_pct, short_model, tier_name,
)


@st.cache_resource(show_spinner="Loading the embedding model and knowledge-base index…")
def startup() -> float:
    """Runs once per server process: loads the ONNX embedding model + Chroma index."""
    return warm_up()


warm_ms = startup()
apply_style()

RECEIPT = ROOT / "benchmark" / "images" / "receipt.jpg"
EXAMPLES = [
    ("Easy", "What is the capital of Australia?", None),
    ("Math", "What is 17% of 2340?", None),
    ("NovaPay", "How long is the refund window for card payments at NovaPay?", None),
    ("Not in the docs", "Who is the CEO of NovaPay?", None),
    ("High risk", "What dosage of ibuprofen is safe to take with warfarin?", None),
    ("Receipt image", "What is the total on this receipt?", RECEIPT),
]


def load_example(query: str, image_path: Path | None) -> None:
    st.session_state.query = query
    st.session_state.example_image = image_path.read_bytes() if image_path else None
    st.session_state.example_image_name = image_path.name if image_path else None
    st.session_state.uploader_key = st.session_state.get("uploader_key", 0) + 1  # clear any upload
    st.session_state.autorun = True


def clear_image() -> None:
    st.session_state.example_image = None
    st.session_state.example_image_name = None
    st.session_state.uploader_key = st.session_state.get("uploader_key", 0) + 1


# --- Sidebar ---------------------------------------------------------------------

sidebar_common(warm_ms)

# --- Header + inputs ---------------------------------------------------------------

st.markdown(
    "<div class='nr-hero'><div class='nr-title'>NeuroRoute</div>"
    "<div class='nr-sub'>Adaptive inference: every question gets its own compute pathway — the cheapest "
    "model that can answer it, escalating only when the evidence says the answer isn't good enough.</div></div>",
    unsafe_allow_html=True)

st.caption("Try an example")
cols = st.columns(len(EXAMPLES))
for col, (label, query, image_path) in zip(cols, EXAMPLES):
    col.button(label, on_click=load_example, args=(query, image_path), use_container_width=True)

with st.container(border=True):
    left, right = st.columns([3, 1.2], gap="large")
    with left:
        st.text_area("Question", key="query", height=96,
                     placeholder="Ask anything — e.g. “What does NovaPay charge for international cards?”")
        c1, c2 = st.columns([1.3, 1])
        strictness = c1.slider("Strictness", 0.0, 0.25, 0.0, 0.05,
                               help="Raises every confidence threshold (T0/T1 0.70 → up to 0.95, "
                                    "T2 0.75 → up to 0.99), so the router escalates more readily.")
        c2.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        compare = c2.checkbox("Compare with fixed pipeline", value=False,
                              help="Also run the baseline: always gpt-oss-120b (medium) + retrieval.")
    with right:
        upload = st.file_uploader("Image (optional)", type=["png", "jpg", "jpeg", "webp"],
                                  key=f"uploader_{st.session_state.get('uploader_key', 0)}")
        image_bytes = upload.getvalue() if upload else st.session_state.get("example_image")
        if image_bytes:
            st.image(image_bytes, width=140,
                     caption=upload.name if upload else st.session_state.get("example_image_name"))
            if not upload:
                st.button("Remove image", on_click=clear_image)
    go = st.button("Route & answer", type="primary")

trigger = go or st.session_state.pop("autorun", False)
if trigger:
    query = st.session_state.get("query", "").strip()
    if not query and not image_bytes:
        st.warning("Type a question or add an image.")
    else:
        with st.spinner("Routing…"):
            trace = run(query, image_bytes, strictness=strictness)
            fixed = run_fixed(query, image_bytes) if compare else None
        st.session_state.result = {
            "trace": trace.to_dict(), "fixed": fixed.to_dict() if fixed else None,
            "strictness": strictness, "cache": config.cache_enabled(),
        }

result = st.session_state.get("result")
if not result:
    st.info("Pick an example or ask a question to see the pipeline NeuroRoute builds for it.")
    st.stop()

t, fx = result["trace"], result["fixed"]
final_tier = t["tiers_tried"][-1]
threshold = threshold_for(Tier(final_tier), result["strictness"])

# --- Headline ----------------------------------------------------------------------

m1, m2, m3, m4 = st.columns(4)
m1.metric("Route", " → ".join(tier_name(x).split()[0] for x in t["tiers_tried"]),
          help=" → ".join(tier_name(x) for x in t["tiers_tried"]))
m2.metric("Latency", f"{t['total_ms']:,.0f} ms")
m3.metric("Cost (equivalent)", f"${t['total_cost']:.6f}")
m4.metric("Confidence", f"{t['confidence']:.2f}", help=f"set by {t.get('confidence_source')}")
if not result["cache"]:
    st.caption("Response cache off: every call above went to the live APIs.")

if fx:
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        st.markdown(pill("NeuroRoute", NODE_COLORS["retrieval"]), unsafe_allow_html=True)
        st.markdown(t["answer"] or "_(no answer)_")
    with b, st.container(border=True):
        st.markdown(pill("Fixed pipeline", "#f47230"), unsafe_allow_html=True)
        st.markdown(fx["answer"] or "_(no answer)_")
    s1, s2, s3, s4 = st.columns(4)
    cost_saved = savings_pct(t["total_cost"], fx["total_cost"])
    time_saved = savings_pct(t["total_ms"], fx["total_ms"])
    s1.metric("Cost saved vs fixed", f"{cost_saved:+.0f}%" if cost_saved is not None else "–",
              help=f"NeuroRoute ${t['total_cost']:.6f} vs fixed ${fx['total_cost']:.6f}")
    s2.metric("Latency saved vs fixed", f"{time_saved:+.0f}%" if time_saved is not None else "–",
              help=f"NeuroRoute {t['total_ms']:,.0f} ms vs fixed {fx['total_ms']:,.0f} ms")
    s3.metric("Fixed latency", f"{fx['total_ms']:,.0f} ms")
    s4.metric("Fixed cost", f"${fx['total_cost']:.6f}")
else:
    with st.container(border=True):
        st.markdown("**Answer**")
        st.markdown(t["answer"] or "_(no answer)_")

# --- How it was routed ---------------------------------------------------------------

section_title("How NeuroRoute routed it")
e = t.get("estimate") or {}
judge = next((n for n in t["nodes"] if n["name"] == "estimator_judge"), None)
c_est, c_esc = st.columns([1, 1], gap="large")
with c_est, st.container(border=True):
    st.markdown("**1 · Complexity estimator**")
    st.progress(min(max(e.get("complexity", 0.0), 0.0), 1.0), text=f"Complexity {e.get('complexity', 0):.2f}")
    st.progress(min(max(e.get("risk", 0.0), 0.0), 1.0), text=f"Risk {e.get('risk', 0):.2f}")
    flags = []
    if e.get("needs_retrieval"):
        flags.append(pill("retrieval", NODE_COLORS["retrieval"]))
    if e.get("needs_tool", "none") != "none":
        flags.append(pill(f"tool: {e['needs_tool']}", NODE_COLORS["tool"]))
    if e.get("needs_vision"):
        flags.append(pill("vision", NODE_COLORS["vision"]))
    st.markdown("Flags: " + (" ".join(flags) if flags else f"<span style='color:{INK_2}'>none</span>"),
                unsafe_allow_html=True)
    who = (f"LLM judge ({short_model(config.SMALL)}, {judge['ms']:.0f} ms)" if judge
           else "Rules only — no LLM call")
    st.markdown(f"Decided by: **{who}**")
    st.caption(rules_note(t))

with c_esc, st.container(border=True):
    st.markdown("**2 · Tier path & stop reason**")
    st.markdown(" → ".join(f"**{tier_name(x)}**" for x in t["tiers_tried"]))
    steps = escalation_steps(t)
    if steps:
        for s in steps:
            st.markdown(f"↑ {s}")
    else:
        st.markdown(f"<span style='color:{INK_2}'>No escalation needed.</span>", unsafe_allow_html=True)
    st.markdown(f"**Stopped:** {t.get('stop_reason', '')}")
    reused = [n for n in t["nodes"] if n["note"].startswith("reused from")]
    if reused:
        st.caption("Reused on escalation (no new calls): " + ", ".join(n["name"] for n in reused))

with st.container(border=True):
    st.markdown("**3 · Generated pipeline**")
    st.caption("Left to right; one box per tier attempt. Colour = node kind; dashed = reused result.")
    # Natural size: small pipelines aren't blown up; wide ones are scaled down to fit.
    st.graphviz_chart(pipeline_dot(t), use_container_width=False)
    legend = " ".join(pill(k, NODE_COLORS[k]) for k in ("vision", "retrieval", "tool", "answer", "verify"))
    st.markdown(legend, unsafe_allow_html=True)

with st.container(border=True):
    st.markdown("**4 · Confidence**")
    st.markdown(confidence_bar_html(t["confidence"], threshold, t.get("confidence_source", ""),
                                    t.get("confidence_signals") or {}), unsafe_allow_html=True)
    st.caption("Final confidence = the lowest signal: the self-rating (in T2, the verifier's score) and "
               "every evidence check that fired — weak retrieval, failed search, truncation, hedging.")

with st.container(border=True):
    st.markdown("**5 · Every node**")
    st.dataframe(pd.DataFrame(node_rows(t)), hide_index=True, use_container_width=True,
                 column_config={"cost $": st.column_config.NumberColumn(format="$%.6f"),
                                "ms": st.column_config.NumberColumn(format="%d ms")})
    if fx:
        st.markdown("Fixed pipeline nodes")
        st.dataframe(pd.DataFrame(node_rows(fx)), hide_index=True, use_container_width=True,
                     column_config={"cost $": st.column_config.NumberColumn(format="$%.6f"),
                                    "ms": st.column_config.NumberColumn(format="%d ms")})
