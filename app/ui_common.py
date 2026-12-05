"""Shared Streamlit bits: page style, sidebar, small HTML pieces."""
from __future__ import annotations

import html
import os

import streamlit as st

from neuroroute import config
from viz import BORDER, FONT, INK, INK_2

CSS = f"""
<style>
  html, body, [class*="css"] {{ font-family: {FONT}; }}
  #MainMenu, footer {{ visibility: hidden; }}
  .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
  .nr-hero {{ margin-bottom: 0.6rem; }}
  .nr-title {{ font-size: 2.1rem; font-weight: 700; color: {INK}; letter-spacing: -0.02em; }}
  .nr-sub {{ color: {INK_2}; font-size: 1.02rem; max-width: 60rem; margin-top: 0.2rem; }}
  .nr-section {{ font-size: 1.15rem; font-weight: 650; color: {INK}; margin: 1.6rem 0 0.6rem; }}
  div[data-testid="stMetric"] {{ background: #ffffff; border: 1px solid {BORDER}; border-radius: 10px;
      padding: 12px 16px; }}
  div[data-testid="stMetricLabel"] p {{ color: {INK_2}; font-size: 0.85rem; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.55rem; font-weight: 650; color: {INK}; }}
  .stButton button {{ border-radius: 8px; }}
  div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 12px; }}
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def pill(text: str, color: str) -> str:
    return (f"<span style='display:inline-block;padding:2px 10px;margin:2px 4px 2px 0;border-radius:999px;"
            f"font-size:12px;color:{INK};background:{color}22;border:1px solid {color}'>{html.escape(text)}</span>")


def section_title(text: str) -> None:
    st.markdown(f"<div class='nr-section'>{html.escape(text)}</div>", unsafe_allow_html=True)


def sidebar_common(warm_ms: float | None = None) -> None:
    with st.sidebar:
        st.markdown("### NeuroRoute")
        use_cache = st.toggle(
            "Response cache", value=st.session_state.get("use_cache", True), key="use_cache",
            help="On: repeated calls are served from disk (fast, free). Off: every call hits the live "
                 "APIs, for honest live latency.")
        if use_cache:
            os.environ.pop("NEUROROUTE_NO_CACHE", None)
        else:
            os.environ["NEUROROUTE_NO_CACHE"] = "1"
        st.caption("Models")
        st.markdown(
            f"- T0: `{config.TIER_BUDGETS['T0_FAST']['model'].split('/')[-1]}` (low)\n"
            f"- T1: `{config.LARGE.split('/')[-1]}` (low / medium)\n"
            f"- T2: `{config.LARGE.split('/')[-1]}` (medium) + `{config.VERIFIER.split('/')[-1]}` verifier\n"
            f"- Vision: `{config.VISION}`\n"
            f"- Judge: `{config.SMALL.split('/')[-1]}`")
        if warm_ms is not None:
            st.caption(f"Embedding model warmed up once at startup ({warm_ms:,.0f} ms).")
