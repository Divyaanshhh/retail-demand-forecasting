"""Look & feel: CSS, colour tokens, Plotly template and small HTML components.

Design notes
* One brand colour (marigold) is reserved for *our forecast*. Everything that is
  history or reference is ink / grey, so the eye lands on the forecast first.
* Series colours come from the validated categorical palette (blue, orange, aqua);
  baselines are neutral grey (dashed) - identity never depends on colour alone.
* Typography: Bricolage Grotesque for headings, Hanken Grotesk for text/numbers.
"""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

INK = "#12303A"
INK_SOFT = "#5B6E75"
PAPER = "#F3F5F4"
SURFACE = "#FFFFFF"
LINE = "#DDE4E3"
GRID = "#E8EDEC"

FORECAST = "#F47230"       # categorical slot 2 - the hero series
FORECAST_FILL = "rgba(244,114,48,0.16)"
ACTUAL = "#23424D"
BASELINE = "#8A969B"
BLUE = "#257DE0"           # slot 1
AQUA = "#00B894"           # slot 3
RED = "#DC3C3D"
GREEN = "#0AAC23"
AMBER = "#FBB315"
SERIOUS = "#F18A59"
UP = "#257DE0"
DOWN = "#EC4647"

FONT = "Hanken Grotesk, system-ui, -apple-system, 'Segoe UI', sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Hanken+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{ font-family: {FONT}; color: {INK}; }}
.stApp {{ background: {PAPER}; }}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stHeader"] {{ background: transparent; height: 0; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1280px; }}

h1, h2, h3, h4 {{ font-family: 'Bricolage Grotesque', {FONT}; letter-spacing: -0.015em; color: {INK}; }}
h1 {{ font-size: 2.05rem; font-weight: 700; margin-bottom: .1rem; }}
h2 {{ font-size: 1.35rem; font-weight: 700; margin-top: 1.4rem; }}
h3 {{ font-size: 1.05rem; font-weight: 700; }}
p, li {{ line-height: 1.55; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{ background: {INK}; border-right: none; }}
[data-testid="stSidebar"] * {{ color: #E6EEEC; }}
[data-testid="stSidebar"] .brand {{ font-family: 'Bricolage Grotesque', {FONT}; font-size: 1.55rem; font-weight: 700;
    letter-spacing: -0.02em; color: #FFFFFF; line-height: 1.05; }}
[data-testid="stSidebar"] .brand b {{ color: {FORECAST}; font-weight: 700; }}
[data-testid="stSidebar"] .tag {{ font-size: .8rem; color: #9FB5B3; margin-top: .25rem; line-height: 1.35; }}
[data-testid="stSidebar"] .stamp {{ font-size: .78rem; color: #9FB5B3; line-height: 1.5;
    border-top: 1px solid rgba(255,255,255,.12); padding-top: .8rem; margin-top: 1.2rem; }}
[data-testid="stSidebar"] .stamp b {{ color: #FFFFFF; font-weight: 600; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: .15rem; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: .55rem .75rem; border-radius: 8px; width: 100%;
    cursor: pointer; border-left: 3px solid transparent; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none !important; }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: .98rem; font-weight: 500; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,.07); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background: rgba(244,114,48,.16);
    border-left-color: {FORECAST}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: #FFFFFF; font-weight: 700; }}

/* ---------- page header ---------- */
.lede {{ font-size: 1.12rem; line-height: 1.5; max-width: 62rem; color: {INK}; margin: .2rem 0 1.1rem; }}
.lede b {{ font-weight: 700; }}
.pagehead {{ margin-bottom: .6rem; }}
.pagehead .sub {{ color: {INK_SOFT}; font-size: .98rem; margin-top: .1rem; }}

/* ---------- KPI strip (a ledger, not a wall of cards) ---------- */
.strip {{ display: flex; flex-wrap: wrap; background: {SURFACE}; border: 1px solid {LINE}; border-radius: 10px;
    margin: .4rem 0 1.2rem; }}
.strip .k {{ flex: 1 1 140px; padding: .85rem 1rem; border-right: 1px solid {LINE}; min-width: 140px; }}
.strip .k:last-child {{ border-right: none; }}
.strip .lab {{ font-size: .78rem; color: {INK_SOFT}; font-weight: 500; }}
.strip .val {{ white-space: nowrap; font-family: 'Bricolage Grotesque', {FONT}; font-size: 1.4rem; font-weight: 700; line-height: 1.2;
    letter-spacing: -0.02em; margin-top: .1rem; }}
.strip .sub {{ font-size: .8rem; color: {INK_SOFT}; margin-top: .05rem; }}
.strip .sub.up {{ color: #006C10; }}
.strip .sub.down {{ color: #B42525; }}
.strip .sub.warn {{ color: #8A5A00; }}

/* ---------- callouts & chips ---------- */
.note {{ background: {SURFACE}; border: 1px solid {LINE}; border-left: 4px solid {FORECAST}; border-radius: 6px;
    padding: .8rem 1rem; font-size: .93rem; line-height: 1.5; margin: .6rem 0 1rem; }}
.note.quiet {{ border-left-color: {INK_SOFT}; }}
.chips {{ display: flex; flex-wrap: wrap; gap: .45rem; margin: .2rem 0 .8rem; }}
.chip {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 999px; padding: .22rem .7rem;
    font-size: .82rem; color: {INK}; }}
.chip b {{ font-weight: 700; }}
.evt {{ display: inline-block; background: #FFF1E8; border: 1px solid #F8C9AC; color: #7A3410; border-radius: 6px;
    padding: .3rem .6rem; margin: 0 .4rem .4rem 0; font-size: .86rem; }}
.badge {{ display: inline-block; border-radius: 5px; padding: .08rem .45rem; font-size: .76rem; font-weight: 600; }}
.badge.synth {{ background: #FFF4D6; color: #6B4A00; border: 1px solid #F1D48A; }}

/* ---------- widgets ---------- */
[data-testid="stPlotlyChart"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 10px; padding: .4rem .5rem; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 10px; overflow: hidden; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: .5rem 0; font-weight: 600; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 8px; font-weight: 600; }}
[data-testid="stExpander"] {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 10px; }}
label p {{ font-weight: 600; font-size: .88rem; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_head(title: str, sub: str = ""):
    st.markdown(f"<div class='pagehead'><h1>{title}</h1><div class='sub'>{sub}</div></div>",
                unsafe_allow_html=True)


def lede(html: str):
    st.markdown(f"<div class='lede'>{html}</div>", unsafe_allow_html=True)


def note(html: str, quiet: bool = False):
    st.markdown(f"<div class='note{' quiet' if quiet else ''}'>{html}</div>", unsafe_allow_html=True)


def strip(items):
    """items: list of (label, value, sub, tone) with tone in {'', 'up', 'down', 'warn'}."""
    cells = "".join(
        f"<div class='k'><div class='lab'>{lab}</div><div class='val'>{val}</div>"
        f"<div class='sub {tone}'>{sub}</div></div>" for lab, val, sub, tone in items)
    st.markdown(f"<div class='strip'>{cells}</div>", unsafe_allow_html=True)


def chips(pairs):
    html = "".join(f"<span class='chip'>{k}: <b>{v}</b></span>" for k, v in pairs)
    st.markdown(f"<div class='chips'>{html}</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ plotly helpers
def style(fig: go.Figure, height: int = 380, legend: bool = True, ytitle: str | None = None,
          unified: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK, size=13), hovermode="x unified" if unified else "closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=12),
                    bgcolor="rgba(0,0,0,0)"),
        showlegend=legend, hoverlabel=dict(font=dict(family=FONT, size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickfont=dict(color=INK_SOFT), zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_SOFT), title=ytitle,
                     title_font=dict(color=INK_SOFT, size=12))
    return fig


def forecast_zone(fig: go.Figure, x0, x1, label: str = "Forecast"):
    fig.add_shape(type="rect", xref="x", yref="paper", x0=x0, x1=x1, y0=0, y1=1,
                  fillcolor="rgba(18,48,58,0.04)", line=dict(width=0), layer="below")
    fig.add_annotation(x=x0, xref="x", y=1, yref="paper", text=label, showarrow=False, xanchor="left",
                       yanchor="top", font=dict(size=11, color=INK_SOFT), xshift=6, yshift=-4)


def event_marker(fig: go.Figure, x, label: str, level: int = 0):
    """Dotted marker with a label; ``level`` staggers neighbouring labels vertically."""
    top = 0.97 - 0.065 * level
    fig.add_shape(type="line", xref="x", yref="paper", x0=x, x1=x, y0=0, y1=top - 0.03,
                  line=dict(color="#C9A383", width=1, dash="dot"))
    fig.add_annotation(x=x, xref="x", y=top, yref="paper", text=label, showarrow=False, xanchor="center",
                       yanchor="middle", font=dict(size=10.5, color="#7A3410"), bgcolor="rgba(255,255,255,.85)")


def fmt_int(x: float) -> str:
    return f"{x:,.0f}"


def fmt_big(x: float, prefix: str = "") -> str:
    a = abs(x)
    if a >= 1e7:
        return f"{prefix}{x / 1e7:.2f} Cr"
    if a >= 1e5:
        return f"{prefix}{x / 1e5:.1f} L"
    if a >= 1e3:
        return f"{prefix}{x / 1e3:.1f}K"
    return f"{prefix}{x:,.0f}"


def fmt_units(x: float) -> str:
    if abs(x) >= 1e6:
        return f"{x / 1e6:.2f}M"
    if abs(x) >= 1e3:
        return f"{x / 1e3:.1f}K"
    return f"{x:,.0f}"


def pct(x: float, signed: bool = True) -> str:
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"
