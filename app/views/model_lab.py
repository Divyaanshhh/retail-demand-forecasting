"""Model lab: accuracy, calibration, explainability and methodology."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as T
from data_access import Bundle, read_csv, read_parquet

MODEL_COLORS = {"LightGBM": T.FORECAST, "Seasonal naive": T.BASELINE, "Weekday avg (4w)": T.AQUA,
                "Moving avg (28d)": T.ACTUAL}


def _hbar(df, x, y, title, key, fmt="{:+.0%}", color=T.FORECAST, height=330):
    df = df.sort_values(x)
    fig = go.Figure(go.Bar(x=df[x] * 100, y=df[y], orientation="h", marker_color=color,
                           text=[fmt.format(v) for v in df[x]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    T.style(fig, height, legend=False, unified=False)
    fig.update_xaxes(title=title, range=[0, max(df[x].max() * 100 * 1.18, 5)])
    fig.update_yaxes(title=None)
    st.plotly_chart(fig, width="stretch", key=key)


def render(b: Bundle):
    s = b.summary
    T.page_head("Model lab", "How accurate it is, how sure it is, and what it has learned.")

    if s.get("fast_mode"):
        T.note("These artifacts come from a <b>fast smoke-test run</b> (few trees, small ARIMA sample). "
               "Run <code>python -m src.train</code> for the full results.")

    T.strip([
        ("MAE vs seasonal naive", f"{s['lift_vs_seasonal_naive']:.1%} lower", f"{s['mae_lightgbm']:.3f} vs {s['mae_seasonal_naive']:.3f} units/day", "up"),
        ("MAE vs 4-week weekday average", f"{s['lift_vs_weekday_avg']:.1%} lower", "a much tougher baseline", "up"),
        ("WAPE", f"{s['wape_lightgbm']:.1%}", "volume-weighted error", ""),
        ("Bias", f"{s['bias_lightgbm']:+.1%}", "forecast minus actual volume", ""),
        ("Backtest", f"{s['folds']} × 28 days", f"{s['n_skus']:,} products per fold", ""),
    ])

    # ------------------------------------------------------------------- accuracy
    st.markdown("## Accuracy")
    pooled = read_csv("metrics_pooled.csv").rename(columns={"model": "Model"})
    st.dataframe(pooled, hide_index=True, width="stretch", column_config={
        "MAE": st.column_config.NumberColumn(format="%.3f"), "RMSE": st.column_config.NumberColumn(format="%.3f"),
        "WAPE": st.column_config.NumberColumn(format="percent"), "Bias": st.column_config.NumberColumn(format="percent"),
        "MAE vs seasonal naive": st.column_config.NumberColumn(format="percent")})
    st.caption("Rolling-origin backtest: for each of three origins the model is trained only on earlier data, then forecasts the next 28 days "
               "for every product. Metrics pool all three folds. The seasonal naive baseline repeats the same weekday from last week.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Error by forecast horizon")
        h = read_csv("metrics_by_horizon.csv")
        fig = go.Figure()
        for m, col in MODEL_COLORS.items():
            fig.add_trace(go.Scatter(x=h.horizon, y=h[m], name=m, mode="lines",
                                     line=dict(color=col, width=3 if m == "LightGBM" else 1.6,
                                               dash="dash" if m == "Seasonal naive" else "solid")))
        T.style(fig, 340, ytitle="MAE (units per product-day)")
        fig.update_xaxes(title="Days ahead", tickvals=[1, 7, 14, 21, 28], range=[1, 28.6])
        st.plotly_chart(fig, width="stretch", key="ml_h")
    with c2:
        st.markdown("### Stability across folds")
        f = read_csv("metrics_by_fold.csv")
        fig = go.Figure()
        for m, col in MODEL_COLORS.items():
            d = f[f.model == m]
            fig.add_trace(go.Bar(x=[f"Fold {k}<br>{o}" for k, o in zip(d.fold, d.origin)], y=d.MAE, name=m, marker_color=col,
                                 marker_line=dict(color="#FFFFFF", width=1.5)))
        fig.update_layout(barmode="group")
        T.style(fig, 340, ytitle="MAE", unified=False)
        st.plotly_chart(fig, width="stretch", key="ml_f")
    st.caption("Later folds include Diwali and the lead-up to Christmas, so absolute errors rise with volume. "
               "The ranking of models does not change.")

    st.markdown("### Where the lift comes from")
    c1, c2 = st.columns(2, gap="large")
    cat = read_csv("metrics_by_category.csv")
    pat = read_csv("metrics_by_pattern.csv")
    with c1:
        _hbar(cat, "MAE lift vs seasonal naive", "category", "MAE reduction vs seasonal naive (%)", "ml_cat")
    with c2:
        _hbar(pat, "MAE lift vs seasonal naive", "pattern", "MAE reduction vs seasonal naive (%)", "ml_pat")
    st.caption("Patterns follow the Syntetos-Boylan classes (smooth, erratic, intermittent, lumpy), computed from history before the first fold.")

    st.markdown("### Against ARIMA")
    ar = read_csv("metrics_arima_subset.csv").rename(columns={"model": "Model"})
    st.dataframe(ar, hide_index=True, width="stretch", column_config={
        "MAE": st.column_config.NumberColumn(format="%.3f"), "RMSE": st.column_config.NumberColumn(format="%.3f"),
        "WAPE": st.column_config.NumberColumn(format="percent"), "Bias": st.column_config.NumberColumn(format="percent"),
        "MAE vs seasonal naive": st.column_config.NumberColumn(format="percent")})
    st.caption(f"SARIMAX(1,0,1)(1,1,1)₇ with discount and festival regressors, fitted per product. "
               f"One model per series does not scale to 3,200 products, so it is scored on a stratified sample of {s['arima_sample']} "
               f"(same products, same folds). LightGBM is {s['lgbm_vs_arima_subset']:.0%} lower on MAE than ARIMA on that sample, "
               f"and one global model serves every product, including slow movers and new launches.")

    # --------------------------------------------------------------- uncertainty
    st.markdown("## Uncertainty")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Prediction intervals")
        cov = s["coverage_by_pattern"]
        df = pd.DataFrame({"pattern": list(cov), "coverage": list(cov.values())}).sort_values("coverage")
        fig = go.Figure(go.Bar(x=df.coverage * 100, y=df.pattern, orientation="h", marker_color=T.FORECAST,
                               text=[f"{v:.0%}" for v in df.coverage], textposition="outside", cliponaxis=False))
        fig.add_vline(x=80, line=dict(color=T.ACTUAL, width=1.5, dash="dash"),
                      annotation_text="80% target", annotation_position="top")
        T.style(fig, 300, legend=False, unified=False)
        fig.update_xaxes(title="Actuals inside the 80% interval (%)", range=[0, 100])
        fig.update_yaxes(title=None)
        st.plotly_chart(fig, width="stretch", key="ml_cov")
        st.caption(f"Overall coverage on the unseen last fold: {s['interval_coverage_holdout']:.1%}. "
                   "Intervals are Mondrian split-conformal: calibrated per forecast-size bin and horizon bucket on earlier folds only.")
    with c2:
        st.markdown("### Safety stock quantiles")
        lt = s.get("leadtime_calibration_95_by_volume", {})
        df = pd.DataFrame({"Lead-time demand (units)": list(lt),
                           "Covered by 95% quantile": [f"{v:.1%}" for v in lt.values()]})
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption("Quantiles come from cumulative backtest errors. They land close to the target for busy products and run "
                   "conservative for very slow movers, where demand is a handful of discrete units and a count can only be covered "
                   "in whole numbers.")

    # ------------------------------------------------------------ explainability
    st.markdown("## What the model learned")
    imp = read_csv("importance.csv")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Importance by feature group")
        g = imp.groupby("group").gain_share.sum().sort_values()
        fig = go.Figure(go.Bar(x=g.values * 100, y=g.index, orientation="h", marker_color=T.ACTUAL,
                               text=[f"{v:.0%}" for v in g.values], textposition="outside", cliponaxis=False))
        T.style(fig, 300, legend=False, unified=False)
        fig.update_xaxes(title="Share of total gain (%)", range=[0, g.max() * 118])
        st.plotly_chart(fig, width="stretch", key="ml_grp")
    with c2:
        st.markdown("### Top features")
        top = imp.head(12).sort_values("gain_share")
        fig = go.Figure(go.Bar(x=top.gain_share * 100, y=top.feature, orientation="h", marker_color=T.ACTUAL,
                               text=[f"{v:.1%}" for v in top.gain_share], textposition="outside", cliponaxis=False))
        T.style(fig, 300, legend=False, unified=False)
        fig.update_xaxes(title="Share of total gain (%)", range=[0, top.gain_share.max() * 118])
        st.plotly_chart(fig, width="stretch", key="ml_top")

    st.markdown("### Does it learn price response?")
    el = read_parquet("elasticity_audit.parquet")
    xs = np.linspace(el.true_elasticity.min(), el.true_elasticity.max(), 40)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=el.true_elasticity, y=el.uplift_pct * 100, mode="markers", name="Products",
                             marker=dict(color=T.FORECAST, size=6, opacity=0.55, line=dict(width=0)),
                             hovertemplate="elasticity %{x:.2f}<br>model uplift %{y:+.0f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=(0.8 ** xs - 1) * 100, mode="lines", name="Price effect alone",
                             line=dict(color=T.ACTUAL, width=2, dash="dash")))
    T.style(fig, 340, unified=False)
    fig.update_xaxes(title="True price elasticity used to generate the data")
    fig.update_yaxes(title="Model-implied uplift from a 20% discount (%)")
    st.plotly_chart(fig, width="stretch", key="ml_el")
    st.caption(f"Because the data is synthetic, the true elasticity of every product is known. The model never sees it, "
               f"yet its promotion response ranks products correctly (Spearman ρ = {s['elasticity_spearman']:.2f}). "
               f"The dashed line is the price effect alone; the generator also adds a display lift on promoted days, so the true response sits above it.")

    # ------------------------------------------------------------- methodology
    st.markdown("## Method")
    with st.expander("How it works", expanded=False):
        st.markdown("""
**Data.** 3,200 products × 730 days of daily units, regular price, discount and promo flag, plus a calendar of Indian festivals and sale events.

**Features (41).** Lags (1, 2, 3, 7, 14, 21, 28 days); rolling mean, standard deviation and zero-share over 7–91 days; same-weekday averages;
price, discount, promo run length and days since last promo; day-of-week, month, payday week, holidays, festival intensity and distance to the next festival; category and brand tier.

**Model.** One global LightGBM with a Tweedie objective (non-negative, zero-inflated counts) trained across all products, so slow movers and new launches borrow strength from similar items.
Forecasts are recursive: each day's prediction feeds the next day's lags, while price, promotions and the calendar are known in advance.

**Baselines.** Seasonal naive (same weekday last week), 4-week same-weekday average, 28-day moving average and per-series SARIMAX.

**Validation.** Three rolling origins, each forecasting 28 days it has never seen. Demand segments and interval calibration use only earlier data.

**Uncertainty.** Mondrian split-conformal intervals for each product-day. Empirical lead-time quantiles feed safety stock.

**Explanations.** LightGBM's exact SHAP contributions, grouped into recent demand, weekly rhythm, seasonality and festivals, price and promotions, and product profile.
""")
    with st.expander("About the data", expanded=False):
        st.markdown("""
<span class='badge synth'>Synthetic</span> The sales are **generated**, not scraped from a real retailer. The generator (`src/data_gen.py`) simulates
intermittent slow movers, weekly and yearly seasonality, festival lifts, price elasticity, promotions with post-promo dips, payday effects, new-product ramp-ups and random demand shocks.
Festival dates are approximate. Because the generating process is known, the model can be audited against ground truth, as in the elasticity check above.

To use real data, write the same three tables (`sku_master`, `sales`, `future_plan`) to `data/` and run `python -m src.train`.
""", unsafe_allow_html=True)
