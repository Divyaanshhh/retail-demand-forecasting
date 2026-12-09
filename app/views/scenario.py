"""Scenario lab: re-forecast under a different promotion / price plan."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as T
from data_access import Bundle
from src.config import CATEGORY_LIST
from src.engine import Scenario

SWEEP = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


@st.cache_data(show_spinner=False, max_entries=64)
def _run(_b: Bundle, sel: tuple, discount: float, start: int, end: int, price_change: float):
    sel_a = np.array(sel)
    sc = Scenario(discount=discount, start=start, end=end, price_change=price_change)
    preds = _b.engine.forecast(_b.model, _b.T, sel=sel_a, scenario=sc)
    rev, prof = _b.engine.money(preds, _b.T, sel=sel_a, scenario=sc)
    return preds, rev, prof


def render(b: Bundle):
    sku = b.sku
    H = len(b.fdates)
    T.page_head("Scenario lab", "Change the promotion plan and see how demand, sales and profit respond. "
                                "The model re-forecasts every day of the window.")

    with st.container(border=True):
        a, c = st.columns([1.1, 2.2])
        scope = a.radio("Apply to", ["One product", "A category", "Top 200 products"], key="sc_scope")
        if scope == "One product":
            top = sku.sort_values("fc28_revenue", ascending=False).index.tolist()
            i = c.selectbox("Product", top, key="sc_sku", format_func=lambda i: f"{sku.sku_code[i]} · {sku['name'][i]}")
            sel = (int(i),)
            title = sku["name"][i]
        elif scope == "A category":
            cat = c.selectbox("Category", CATEGORY_LIST, key="sc_cat")
            sel = tuple(int(x) for x in sku.index[sku.category == cat])
            title = f"{cat} ({len(sel)} products)"
        else:
            sel = tuple(int(x) for x in sku.sort_values("fc28_revenue", ascending=False).index[:200])
            title = "Top 200 products by forecast revenue"

        d1, d2, d3 = st.columns(3)
        disc = d1.slider("Discount depth", 0, 50, 20, 5, format="%d%%", key="sc_disc") / 100
        win = d2.select_slider("Promotion window", options=list(range(H)), value=(5, 11), key="sc_win",
                               format_func=lambda k: b.fdates[k].strftime("%d %b"))
        pc = d3.slider("Regular price change", -15, 15, 0, 1, format="%d%%", key="sc_pc",
                       help="Permanent change to the regular price, applied from the start of the window.") / 100

    with st.spinner("Re-forecasting…"):
        preds, rev, prof = _run(b, sel, disc, win[0], win[1], pc)
    ia = np.array(sel)
    base_u, base_r, base_p = b.preds[ia], b.rev[ia], b.profit[ia]

    du, dr, dp = preds.sum() / base_u.sum() - 1, rev.sum() / base_r.sum() - 1, prof.sum() / base_p.sum() - 1
    after = slice(win[1] + 1, H)
    hang = (preds[:, after].sum() / base_u[:, after].sum() - 1) if win[1] < H - 1 else 0.0
    tone = lambda v: "up" if v >= 0 else "down"
    T.strip([
        ("Units", T.fmt_units(preds.sum()), f"{T.pct(du)} vs current plan", tone(du)),
        ("Sales", T.fmt_big(rev.sum(), "₹"), f"{T.pct(dr)} vs current plan", tone(dr)),
        ("Gross profit", T.fmt_big(prof.sum(), "₹"), f"{T.pct(dp)} vs current plan", tone(dp)),
        ("After the promotion", T.pct(hang), "units in the days after the window" if win[1] < H - 1 else "window runs to the end",
         tone(hang)),
    ])

    fig = go.Figure()
    fd = b.fdates
    x0, x1 = fd[win[0]] - pd.Timedelta(hours=12), fd[win[1]] + pd.Timedelta(hours=12)
    fig.add_shape(type="rect", xref="x", yref="paper", x0=x0, x1=x1, y0=0, y1=1, fillcolor="rgba(251,179,21,0.20)",
                  line=dict(width=0), layer="below")
    fig.add_trace(go.Scatter(x=fd, y=base_u.sum(0), name="Current plan", mode="lines",
                             line=dict(color=T.BASELINE, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=fd, y=preds.sum(0), name="Scenario", mode="lines+markers",
                             line=dict(color=T.FORECAST, width=2.8), marker=dict(size=5)))
    T.style(fig, 360, ytitle="Units per day")
    fig.add_annotation(x=fd[win[0]] + (fd[win[1]] - fd[win[0]]) / 2, xref="x", y=1, yref="paper", yanchor="top",
                       text=f"{disc:.0%} off" if disc > 0 else "no promo", showarrow=False,
                       font=dict(size=11, color="#6B4A00"))
    st.markdown(f"### {title}")
    st.plotly_chart(fig, width="stretch", key="sc_chart")

    # -------------------------------------------------------- discount sweep
    st.markdown("### How deep should the discount be?")
    rows = []
    with st.spinner("Testing discount depths…"):
        for d in SWEEP:
            p_, r_, g_ = _run(b, sel, d, win[0], win[1], pc)
            rows.append((d, p_.sum(), r_.sum(), g_.sum()))
    sw = pd.DataFrame(rows, columns=["discount", "units", "revenue", "profit"])
    ref = sw.iloc[0]
    best = sw.loc[sw.profit.idxmax()]
    fig2 = go.Figure()
    for col, name, color in [("units", "Units", T.ACTUAL), ("revenue", "Sales", T.BLUE), ("profit", "Gross profit", T.FORECAST)]:
        fig2.add_trace(go.Scatter(x=sw.discount * 100, y=(sw[col] / ref[col] - 1) * 100, name=name, mode="lines+markers",
                                  line=dict(color=color, width=2.8 if col == "profit" else 2), marker=dict(size=6),
                                  hovertemplate="%{y:+.1f}%"))
    fig2.add_hline(y=0, line=dict(color=T.LINE, width=1))
    fig2.add_annotation(x=best.discount * 100, y=(best.profit / ref.profit - 1) * 100, text="profit peak", showarrow=True,
                        arrowhead=2, ax=0, ay=-32, font=dict(size=11, color=T.INK))
    T.style(fig2, 340, ytitle="Change vs no promotion (%)")
    fig2.update_xaxes(title="Discount depth (%)", ticksuffix="%")
    st.plotly_chart(fig2, width="stretch", key="sc_sweep")

    if best.discount == 0:
        msg = "In this window, discounting <b>lowers</b> gross profit at every depth tested; the extra units do not cover the margin given away."
    else:
        msg = (f"For this window the profit-maximising discount is about <b>{best.discount:.0%}</b>: "
               f"{(best.profit / ref.profit - 1) * 100:+.1f}% gross profit and {(best.units / ref.units - 1) * 100:+.1f}% units "
               f"versus no promotion.")
    T.note(msg + " Profit uses each product's unit cost, so low-margin categories reach their peak at shallower discounts.")
    st.caption("Estimates come from the model's learned relationship between price, promotions and sales. Treat them as "
               "directional: promotions that look very different from anything in the history are extrapolations. "
               "The Model lab page checks the learned response against the elasticities used to generate the data.")
