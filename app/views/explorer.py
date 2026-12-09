"""Product explorer: one SKU's forecast, backtest and the drivers behind it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as T
from data_access import Bundle, backtest_for
from src.calendar_utils import EVENT_DATES
from src.config import CATEGORY_LIST
from src.features import GROUP_NAMES


def _runs(mask: np.ndarray):
    """Start/end indices of consecutive True runs."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _promo_shading(fig, b: Bundle, i: int, dates: pd.DatetimeIndex, t_from: int):
    disc = b.panel.disc[i, t_from:t_from + len(dates)]
    for a, z in _runs(disc > 0):
        fig.add_shape(type="rect", xref="x", yref="paper", x0=dates[a] - pd.Timedelta(hours=12),
                      x1=dates[z] + pd.Timedelta(hours=12), y0=0, y1=1, fillcolor="rgba(251,179,21,0.20)",
                      line=dict(width=0), layer="below")
        fig.add_annotation(x=dates[a] + (dates[z] - dates[a]) / 2, xref="x", y=0.02, yref="paper",
                           text=f"{disc[a:z + 1].max():.0%} off", showarrow=False, yanchor="bottom",
                           font=dict(size=10, color="#6B4A00"))


def render(b: Bundle):
    sku, P = b.sku, b.panel
    T.page_head("Product explorer", "Pick any of the 3,200 products to see its forecast, how it performed in the "
                                    "last backtest, and what is driving the numbers.")

    c1, c2, c3 = st.columns([1.1, 2.4, 1.2])
    cat = c1.selectbox("Category", ["All categories"] + CATEGORY_LIST, key="ex_cat")
    pool = sku if cat == "All categories" else sku[sku.category == cat]
    pool = pool.sort_values("fc28_revenue", ascending=False)
    ids = pool.index.tolist()
    sel = c2.selectbox("Product (sorted by forecast revenue)", ids, key=f"ex_sku_{cat}",
                       format_func=lambda i: f"{sku.sku_code[i]} · {sku['name'][i]}")
    show_arima = c3.toggle("Show ARIMA benchmark", value=True, key="ex_arima",
                           help="ARIMA was fitted on a stratified sample of SKUs only (it is slow at 3,000+ series).")
    i = int(sel)
    r = sku.iloc[i]
    Tn = b.T
    fd = b.fdates
    H = len(fd)

    pat_help = {"Smooth": "regular, predictable demand", "Erratic": "regular timing, variable size",
                "Intermittent": "many zero-sales days", "Lumpy": "zero days and variable size"}
    T.chips([("Category", r.category), ("Price", f"₹{r.list_price:,.0f}"), ("Pattern", f"{r.pattern} ({pat_help[r.pattern]})"),
             ("ABC-XYZ", r.abc_xyz), ("Lead time", f"{r.lead_time_days} d"),
             ("On hand", f"{r.on_hand_units:,} units")])

    planned = b.panel.disc[i, Tn:Tn + H]
    promo_days = int((planned > 0).sum())
    pk = int(b.preds[i].argmax())
    T.strip([
        ("Forecast, next 28 days", f"{r.fc28_units:,.0f} units", f"{T.pct(r.fc_change_pct)} vs last 28 days",
         "up" if r.fc_change_pct >= 0 else "down"),
        ("Sales", T.fmt_big(r.fc28_revenue, "₹"), f"{r.fc28_profit / max(r.fc28_revenue, 1):.0%} gross margin", ""),
        ("Peak day", f"{fd[pk]:%a %d %b}", f"{b.preds[i, pk]:.1f} units expected", ""),
        ("Planned promo days", f"{promo_days}", "in the forecast window" if promo_days else "none planned", ""),
    ])

    tab_f, tab_b, tab_w = st.tabs(["Forecast", "Backtest", "Why this forecast"])

    # ------------------------------------------------------------- forecast
    with tab_f:
        hist_n = 90
        hx = P.dates[-hist_n:]
        hy = P.S[i, -hist_n:]
        fig = go.Figure()
        _promo_shading(fig, b, i, hx.append(fd), Tn - hist_n)
        fig.add_trace(go.Scatter(x=hx, y=hy, name="Actual", mode="lines+markers",
                                 line=dict(color=T.ACTUAL, width=1.4), marker=dict(size=4)))
        fig.add_trace(go.Scatter(x=list(fd) + list(fd[::-1]), y=list(b.hi[i]) + list(b.lo[i][::-1]), fill="toself",
                                 fillcolor=T.FORECAST_FILL, line=dict(width=0), name="80% interval", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fd, y=b.snaive[i], name="Seasonal naive", mode="lines",
                                 line=dict(color=T.BASELINE, width=1.4, dash="dash")))
        if show_arima and not np.isnan(b.arima[i]).all():
            fig.add_trace(go.Scatter(x=fd, y=b.arima[i], name="ARIMA", mode="lines",
                                     line=dict(color=T.BLUE, width=1.8)))
        fig.add_trace(go.Scatter(x=fd, y=b.preds[i], name="LightGBM forecast", mode="lines+markers",
                                 line=dict(color=T.FORECAST, width=2.8), marker=dict(size=5)))
        T.style(fig, 400, ytitle="Units per day")
        T.forecast_zone(fig, fd[0], fd[-1] + pd.Timedelta(days=1))
        evs = [(n_, pd.Timestamp(d_)) for n_, d_ in EVENT_DATES if hx[0] <= pd.Timestamp(d_) <= fd[-1]]
        for k, (name, d) in enumerate(sorted(evs, key=lambda e: e[1])):
            T.event_marker(fig, d, name, level=k % 2)
        st.plotly_chart(fig, width="stretch", key="ex_fc")
        if show_arima and np.isnan(b.arima[i]).all():
            st.caption("This product is not in the ARIMA benchmark sample, so only the baseline and LightGBM are shown.")
        st.caption("Amber shading marks promotions (past and planned). The interval comes from conformal calibration on backtest errors.")
        out = pd.DataFrame({"date": fd, "forecast": b.preds[i].round(2), "p10": b.lo[i].round(1), "p90": b.hi[i].round(1),
                            "price": b.price[i].round(2), "discount": planned})
        st.download_button("Download this forecast (CSV)", out.to_csv(index=False).encode(),
                           file_name=f"forecast_{r.sku_code}.csv", mime="text/csv", key="ex_dl")

    # ------------------------------------------------------------- backtest
    with tab_b:
        bt = backtest_for(i)
        bx = pd.to_datetime(bt["date"])
        models = {"Seasonal naive": ("snaive", T.BASELINE, "dash"), "Weekday avg (4w)": ("wavg", T.AQUA, "dot"),
                  "ARIMA": ("arima", T.BLUE, "solid")}
        pick = st.multiselect("Compare against", list(models), default=["Seasonal naive"], key="ex_bt_pick")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(bx) + list(bx[::-1]), y=list(bt.p90) + list(bt.p10[::-1]), fill="toself",
                                 fillcolor=T.FORECAST_FILL, line=dict(width=0), name="80% interval", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=bx, y=bt.actual, name="Actual", mode="lines+markers",
                                 line=dict(color=T.ACTUAL, width=1.8), marker=dict(size=5)))
        for m in pick:
            col, color, dash = models[m]
            if not bt[col].isna().all():
                fig.add_trace(go.Scatter(x=bx, y=bt[col], name=m, mode="lines", line=dict(color=color, width=1.6, dash=dash)))
        fig.add_trace(go.Scatter(x=bx, y=bt.lightgbm, name="LightGBM", mode="lines",
                                 line=dict(color=T.FORECAST, width=2.8)))
        T.style(fig, 380, ytitle="Units per day")
        st.plotly_chart(fig, width="stretch", key="ex_bt")
        mae = lambda c: float(np.abs(bt.actual - bt[c]).mean())
        parts = [("LightGBM", f"{mae('lightgbm'):.2f}"), ("Seasonal naive", f"{mae('snaive'):.2f}"),
                 ("Weekday avg (4w)", f"{mae('wavg'):.2f}")]
        if not bt.arima.isna().all():
            parts.append(("ARIMA", f"{mae('arima'):.2f}"))
        T.chips([(k + " MAE", v) for k, v in parts])
        inside = float(((bt.actual >= bt.p10) & (bt.actual <= bt.p90)).mean())
        st.caption(f"Held-out window {bx.iloc[0]:%d %b} – {bx.iloc[-1]:%d %b}: the model never saw these days. "
                   f"{inside:.0%} of this product's actuals fell inside its 80% interval. "
                   f"Single products are noisy; the headline accuracy is measured across all 3,200 on the Model lab page.")

    # ------------------------------------------------------------- explanation
    with tab_w:
        D = b.drivers[i]                                   # (H, G) log-scale contributions
        names = GROUP_NAMES
        keep = [g for g in names if g not in ("Recent demand", "Product profile")]
        rel = {g: np.expm1(D[:, names.index(g)] - np.median(D[:, names.index(g)])) for g in keep}
        colors = {"Weekly & payday rhythm": T.AQUA, "Seasonality & festivals": T.FORECAST,
                  "Price & promotions": T.BLUE}
        fig = go.Figure()
        for g in keep:
            fig.add_trace(go.Scatter(x=fd, y=rel[g] * 100, name=g, mode="lines",
                                     line=dict(color=colors[g], width=2.2)))
        T.style(fig, 360, ytitle="Effect on demand vs a typical day (%)")
        fig.add_hline(y=0, line=dict(color=T.LINE, width=1))
        st.plotly_chart(fig, width="stretch", key="ex_why")

        tot = {g: float(np.max(np.abs(rel[g]))) for g in keep}
        lead = max(tot, key=tot.get)
        day = int(np.argmax(np.abs(rel[lead])))
        bullets = [f"Biggest swing comes from <b>{lead.lower()}</b>: {rel[lead][day] * 100:+.0f}% on {fd[day]:%a %d %b} "
                   f"relative to a typical day in this window."]
        if promo_days:
            pr = rel["Price & promotions"]
            bullets.append(f"Planned promotions lift the {promo_days} promo days by about "
                           f"<b>{pr[planned > 0].mean() * 100:+.0f}%</b> in the model's view.")
        wk = rel["Weekly & payday rhythm"]
        bullets.append(f"Weekly rhythm: strongest on <b>{fd[int(wk.argmax())]:%A}s</b> ({wk.max() * 100:+.0f}%), "
                       f"weakest on <b>{fd[int(wk.argmin())]:%A}s</b> ({wk.min() * 100:+.0f}%).")
        T.note("<br>".join(bullets))
        st.caption("These effects are exact SHAP contributions from the LightGBM model. Because the model uses a log link, "
                   "they multiply: +20% from festivals and +10% from promotions compound to about +32%.")
        rec = np.expm1(D[:, names.index("Recent demand")] - D[:, names.index("Recent demand")].mean())
        st.caption(f"Recent sales level and lags set the baseline; their contribution varies by only "
                   f"{rec.min() * 100:+.0f}% to {rec.max() * 100:+.0f}% across the window as recursive forecasts roll forward.")
