"""Command center: the 28-day network outlook."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as T
from data_access import Bundle, category_mask
from src.calendar_utils import EVENT_DATES, upcoming_events
from src.config import CATEGORY_LIST, EVENT_LIFT
from src.inventory import plan


def _history(b: Bundle, scope: str, metric: str, days: int = 100):
    h = b.hist_cat if scope == "All categories" else b.hist_cat[b.hist_cat.category == scope]
    g = h.groupby("date")[metric].sum().sort_index()
    return g.index[-days:], g.to_numpy()[-days:]


def _events_in(x0, x1):
    out = []
    for name, d in EVENT_DATES:
        d = pd.Timestamp(d)
        if x0 <= d <= x1:
            out.append((name, d))
    return out


def render(b: Bundle):
    s, sku = b.summary, b.sku
    H = b.preds.shape[1]
    fd = b.fdates
    units_fc, rev_fc, prof_fc = b.preds.sum(), b.rev.sum(), b.profit.sum()
    units_prev, rev_prev = sku["last28_units"].sum(), sku["last28_revenue"].sum()
    d_units, d_rev = units_fc / units_prev - 1, rev_fc / rev_prev - 1
    daily = b.preds.sum(0)
    peak = int(daily.argmax())
    inv = plan(b.preds, b.panel.master, b.lt, service=0.95)
    n_crit = int((inv.status == "Stock-out before delivery").sum())
    n_low = int((inv.status == "Below reorder point").sum())
    margin_risk = float(inv.margin_at_risk.sum())

    T.page_head("Command center", f"Network outlook · {fd[0]:%d %b} – {fd[-1]:%d %b %Y} · "
                f"{b.panel.n:,} products · last sales {b.panel.dates[-1]:%d %b %Y}")

    ev = upcoming_events(fd[0], H)
    ev_txt = " and ".join(f"{r.event} on {r.date:%d %b}" for r in ev.itertuples()) or "no major festival"
    T.lede(
        f"Over the next 28 days the model expects <b>{T.fmt_units(units_fc)} units</b> and "
        f"<b>{T.fmt_big(rev_fc, '₹')}</b> in sales, <b>{T.pct(d_units)}</b> in units versus the last 28 days. "
        f"Demand peaks on <b>{fd[peak]:%a %d %b}</b>, around {ev_txt}, and <b>{n_crit} products</b> "
        f"are on course to run out before their next delivery arrives."
    )

    T.strip([
        ("Units, next 28 days", T.fmt_units(units_fc), f"{T.pct(d_units)} vs last 28 days", "up" if d_units >= 0 else "down"),
        ("Sales, next 28 days", T.fmt_big(rev_fc, "₹"), f"{T.pct(d_rev)} vs last 28 days", "up" if d_rev >= 0 else "down"),
        ("Gross profit", T.fmt_big(prof_fc, "₹"), f"{prof_fc / rev_fc:.1%} margin", ""),
        ("MAE vs seasonal naive", f"{s['lift_vs_seasonal_naive']:.0%} lower",
         f"{s['mae_lightgbm']:.2f} vs {s['mae_seasonal_naive']:.2f} units/day", "up"),
        ("80% band coverage", f"{s['interval_coverage_holdout']:.1%}", "on unseen 28-day holdout", ""),
        ("Stock-out risk", f"{n_crit + n_low:,} SKUs", f"{n_crit} critical · {T.fmt_big(margin_risk, '₹')} margin at risk", "warn"),
    ])

    # ------------------------------------------------------------------ hero chart
    c1, c2, _ = st.columns([1.2, 1.2, 3])
    scope = c1.selectbox("Scope", ["All categories"] + CATEGORY_LIST, key="ov_scope")
    metric = c2.radio("Measure", ["units", "revenue"], horizontal=True, key="ov_metric",
                      format_func=lambda m: "Units" if m == "units" else "Sales (₹)")
    m = category_mask(b, scope)
    hx, hy = _history(b, scope, metric)
    fy = (b.preds if metric == "units" else b.rev)[m].sum(0)
    band = b.bands["Network" if scope == "All categories" else scope]
    lo, hi = fy * (1 + band[0]), fy * (1 + band[1])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hx, y=hy, name="Actual", mode="lines", line=dict(color=T.ACTUAL, width=1.8),
                             hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=list(fd) + list(fd[::-1]), y=list(hi) + list(lo[::-1]), fill="toself",
                             fillcolor=T.FORECAST_FILL, line=dict(width=0), name="80% band", hoverinfo="skip"))
    # join history to forecast visually
    fig.add_trace(go.Scatter(x=[hx[-1], fd[0]], y=[hy[-1], fy[0]], mode="lines", showlegend=False,
                             line=dict(color=T.FORECAST, width=1.5, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fd, y=fy, name="Forecast (LightGBM)", mode="lines",
                             line=dict(color=T.FORECAST, width=2.8), hovertemplate="%{y:,.0f}"))
    T.style(fig, 400, ytitle="Units per day" if metric == "units" else "₹ per day")
    T.forecast_zone(fig, fd[0], fd[-1] + pd.Timedelta(days=1))
    for k, (name, d) in enumerate(_events_in(hx[0], fd[-1])):
        T.event_marker(fig, d, name, level=k % 2)
    st.plotly_chart(fig, width="stretch", key="ov_chart")
    st.caption("Shaded band: empirical 80% range of the network-level forecast error from three rolling backtests. "
               "Dotted lines mark festivals and sale events.")

    # ------------------------------------------------------------- category outlook & movers
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.markdown("### Category outlook")
        rows = []
        for c in CATEGORY_LIST:
            mm = category_mask(b, c)
            prev = sku.loc[mm, "last28_units"].sum()
            rows.append((c, b.preds[mm].sum() / prev - 1, b.preds[mm].sum()))
        cdf = pd.DataFrame(rows, columns=["category", "chg", "units"]).sort_values("chg")
        fig2 = go.Figure(go.Bar(
            x=cdf.chg * 100, y=cdf.category, orientation="h",
            marker_color=[T.UP if v >= 0 else T.DOWN for v in cdf.chg],
            text=[f"{v * 100:+.0f}%" for v in cdf.chg], textposition="outside", cliponaxis=False,
            customdata=cdf.units, hovertemplate="%{y}<br>%{x:+.1f}% · %{customdata:,.0f} units<extra></extra>"))
        T.style(fig2, 360, legend=False, unified=False)
        fig2.update_xaxes(title="Forecast units vs last 28 days (%)", zeroline=True, zerolinecolor=T.LINE,
                          range=[min(cdf.chg.min() * 100 - 8, -5), cdf.chg.max() * 100 + 12])
        fig2.update_yaxes(title=None)
        st.plotly_chart(fig2, width="stretch", key="ov_cat")

    with right:
        st.markdown("### Coming up")
        if len(ev):
            chips = ""
            for r in ev.itertuples():
                lifts = EVENT_LIFT[r.event]
                top = max(lifts, key=lifts.get)
                chips += f"<span class='evt'><b>{r.event}</b> · {r.date:%a %d %b} · biggest lift: {top} ({lifts[top] - 1:+.0%})</span>"
            st.markdown(chips, unsafe_allow_html=True)
        st.markdown("### Biggest movers")
        d = sku[sku.last28_units >= 60].copy()
        d["delta"] = d.fc28_units - d.last28_units
        d = d.reindex(d.delta.abs().sort_values(ascending=False).index).head(10)
        d["trend"] = [list(map(float, b.preds[i])) for i in d.index]
        view = pd.DataFrame({"Product": d.sku_code + " · " + d["name"], "Change": d.fc_change_pct,
                             "Daily forecast": d.trend})
        st.dataframe(view, hide_index=True, width="stretch", height=390, column_config={
            "Change": st.column_config.NumberColumn(format="percent", width="small"),
            "Daily forecast": st.column_config.LineChartColumn(width="small"),
            "Product": st.column_config.TextColumn(width="medium")})
