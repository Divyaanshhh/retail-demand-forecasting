"""Inventory planner: reorder points, stock-out radar and purchase suggestions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as T
from data_access import Bundle
from src.config import CATEGORY_LIST, SERVICE_LEVELS
from src.inventory import plan

STATUS_ORDER = ["Stock-out before delivery", "Below reorder point", "Healthy", "Overstock"]
STATUS_COLOR = {"Stock-out before delivery": T.RED, "Below reorder point": T.SERIOUS, "Healthy": T.GREEN,
                "Overstock": T.BASELINE}


def render(b: Bundle):
    sku = b.sku
    T.page_head("Inventory planner", "Turns the forecast into reorder points, safety stock and purchase suggestions.")

    with st.container(border=True):
        a, c, d = st.columns(3)
        service = a.select_slider("Service level", options=SERVICE_LEVELS, value=0.95, key="inv_sl",
                                  format_func=lambda v: f"{v:.1%}".replace(".0%", "%"))
        review = c.slider("Review period (days)", 1, 14, 7, key="inv_rev",
                          help="How often you place orders. The order-up-to level covers lead time plus this period.")
        lead_mode = d.radio("Lead time", ["Supplier lead times", "Same for all"], horizontal=True, key="inv_lm")
        lead_override = None
        if lead_mode == "Same for all":
            lead_override = d.slider("Days", 1, 21, 7, key="inv_lo")

    inv = plan(b.preds, b.panel.master, b.lt, service=service, review_days=review, lead_override=lead_override)
    cats = st.multiselect("Categories", CATEGORY_LIST, default=CATEGORY_LIST, key="inv_cats")
    inv = inv[inv.category.isin(cats)].reset_index(drop=True)

    cnt = inv.status.value_counts()
    n = len(inv)
    T.strip([
        ("Stock-out before delivery", f"{cnt.get('Stock-out before delivery', 0):,}", f"{cnt.get('Stock-out before delivery', 0) / max(n, 1):.1%} of products", "down"),
        ("Below reorder point", f"{cnt.get('Below reorder point', 0):,}", "order today to hold the service level", "warn"),
        ("Overstock", f"{cnt.get('Overstock', 0):,}", "over twice the cover needed", ""),
        ("Margin at risk", T.fmt_big(inv.margin_at_risk.sum(), "₹"), "lost sales before restock arrives", "down"),
        ("Suggested orders", T.fmt_big(inv.order_value.sum(), "₹"), f"{(inv.order_qty > 0).sum():,} products", ""),
    ])

    # ----------------------------------------------------------------- status by category
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("### Where the risk sits")
        tab = inv.groupby(["category", "status"]).size().unstack(fill_value=0).reindex(columns=STATUS_ORDER, fill_value=0)
        tab = tab.loc[tab.sum(1).sort_values().index]
        fig = go.Figure()
        for s in STATUS_ORDER:
            fig.add_trace(go.Bar(y=tab.index, x=tab[s], name=s, orientation="h", marker_color=STATUS_COLOR[s],
                                 marker_line=dict(color="#FFFFFF", width=1.5)))
        fig.update_layout(barmode="stack")
        T.style(fig, 380, unified=False)
        fig.update_xaxes(title="Products")
        st.plotly_chart(fig, width="stretch", key="inv_status")
    with right:
        st.markdown("### How the numbers are set")
        T.note(f"<b>Reorder point</b> = forecast demand over the lead time + safety stock.<br>"
               f"<b>Safety stock</b> is the {service:.1%} quantile of how wrong the cumulative forecast has been "
               f"in backtests, not a normal-distribution guess, so slow movers and long lead times get the "
               f"buffer they actually need.<br><b>Order quantity</b> brings stock up to cover lead time + "
               f"{review}-day review period, rounded up to whole units.", quiet=True)
        by = inv.groupby("category").agg(order_value=("order_value", "sum"), margin=("margin_at_risk", "sum")) / 1e5
        by.index.name = "Category"
        st.dataframe(by.sort_values("order_value", ascending=False).rename(
            columns={"order_value": "Suggested orders", "margin": "Margin at risk"}),
            width="stretch", height=250, column_config={
                "Suggested orders": st.column_config.NumberColumn(format="₹%.1f L"),
                "Margin at risk": st.column_config.NumberColumn(format="₹%.1f L")})

    # --------------------------------------------------------------------- action list
    st.markdown("### Products to act on")
    pick = st.multiselect("Status", STATUS_ORDER, default=STATUS_ORDER[:2], key="inv_status_pick")
    act = inv[inv.status.isin(pick)].sort_values("margin_at_risk", ascending=False)
    view = act[["sku_code", "name", "category", "status", "on_hand", "days_of_cover", "lead_time_d", "stockout_day",
                "reorder_point", "order_qty", "order_value", "margin_at_risk"]].copy()
    view["stockout_day"] = view["stockout_day"].map(lambda v: "after 28 d" if v > 28 else f"day {v}")
    view["reorder_point"] = view["reorder_point"].round(0)
    st.dataframe(view.head(300), hide_index=True, width="stretch", height=400, column_config={
        "sku_code": "SKU", "name": st.column_config.TextColumn("Product", width="large"), "category": "Category",
        "status": "Status", "on_hand": st.column_config.NumberColumn("On hand", format="%d"),
        "days_of_cover": st.column_config.NumberColumn("Days of cover", format="%.1f"),
        "lead_time_d": st.column_config.NumberColumn("Lead time (d)", format="%d"),
        "stockout_day": "Runs out", "reorder_point": st.column_config.NumberColumn("Reorder point", format="%d"),
        "order_qty": st.column_config.NumberColumn("Order qty", format="%d"),
        "order_value": st.column_config.NumberColumn("Order value", format="₹%d"),
        "margin_at_risk": st.column_config.NumberColumn("Margin at risk", format="₹%d")})
    st.download_button("Download purchase suggestions (CSV)", act.to_csv(index=False).encode(),
                       file_name="purchase_suggestions.csv", mime="text/csv", key="inv_dl")

    # -------------------------------------------------------------------- drill down
    if len(act):
        st.markdown("### Stock versus demand")
        ids = act.sku_id.head(50).tolist()
        j = st.selectbox("Product", ids, key="inv_drill",
                         format_func=lambda k: f"{sku.sku_code[k]} · {sku['name'][k]}")
        row = inv[inv.sku_id == j].iloc[0]
        cum = np.cumsum(b.preds[j])
        q = b.lt.cum_quantile(b.preds[j][None, :], service)[0]
        x = np.arange(1, b.preds.shape[1] + 1)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=q, name=f"Demand at {service:.1%} service level", mode="lines",
                                 line=dict(color=T.FORECAST, width=1.6, dash="dash")))
        fig.add_trace(go.Scatter(x=x, y=cum, name="Expected cumulative demand", mode="lines",
                                 line=dict(color=T.FORECAST, width=2.8)))
        fig.add_hline(y=row.on_hand, line=dict(color=T.ACTUAL, width=2),
                      annotation_text=f"On hand: {row.on_hand:,}", annotation_position="top left")
        fig.add_vline(x=row.lead_time_d, line=dict(color=T.INK_SOFT, width=1, dash="dot"),
                      annotation_text=f"Delivery lands (day {row.lead_time_d})", annotation_position="top right")
        T.style(fig, 360, ytitle="Units")
        fig.update_xaxes(title="Days from today", tickvals=[1, 7, 14, 21, 28], range=[1, 28.6])
        st.plotly_chart(fig, width="stretch", key="inv_curve")
        st.caption(f"Stock covers about {row.days_of_cover:.1f} days of expected demand. "
                   f"Suggested order: {int(row.order_qty):,} units ({T.fmt_big(row.order_value, '₹')}).")
