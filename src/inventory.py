"""Forecast-driven inventory planning: reorder points, stock-out radar, suggested orders."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .conformal import LeadTimeQuantiles


def plan(preds: np.ndarray, master: pd.DataFrame, lt: LeadTimeQuantiles, service: float = 0.95,
         review_days: int = 7, lead_override: int | None = None, price_now: np.ndarray | None = None,
         stock_scale: float = 1.0) -> pd.DataFrame:
    """One row per SKU with cover, risk class and a suggested order quantity.

    * demand over the lead time L comes from the cumulative forecast;
    * safety stock = empirical (service-level) quantile of cumulative error - not a normal approximation;
    * order-up-to level covers lead time + review period.
    """
    n, H = preds.shape
    lead = (master["lead_time_days"].to_numpy() if lead_override is None
            else np.full(n, lead_override)).astype(int)
    lead = np.clip(lead, 1, H)
    cover_days = np.clip(lead + review_days, 1, H)
    on_hand = np.round(master["on_hand_units"].to_numpy() * stock_scale)

    cum = np.cumsum(preds, 1)
    cq = lt.cum_quantile(preds, service)
    rows = np.arange(n)
    d_L = cum[rows, lead - 1]
    rop = cq[rows, lead - 1]                      # reorder point = lead-time demand + safety stock
    ss = rop - d_L
    order_up_to = cq[rows, cover_days - 1]
    order_qty = np.ceil(np.maximum(order_up_to - on_hand, 0))

    # day on which stock runs out under the central forecast (H+1 = beyond the window)
    out_day = np.where((cum > on_hand[:, None]).any(1), (cum > on_hand[:, None]).argmax(1) + 1, H + 1)
    days_cover = np.where(preds.mean(1) > 0, on_hand / np.maximum(preds.mean(1), 1e-9), 999)

    status = np.where(on_hand < d_L, "Stock-out before delivery",
                      np.where(on_hand < rop, "Below reorder point",
                               np.where(cum[:, -1] * 1.0 + ss < on_hand * 0.5, "Overstock", "Healthy")))
    unit_margin = (price_now if price_now is not None else master["list_price"].to_numpy()) - master["unit_cost"].to_numpy()
    lost_margin = np.maximum(d_L - on_hand, 0) * unit_margin

    return pd.DataFrame({
        "sku_id": master["sku_id"].to_numpy(), "sku_code": master["sku_code"].to_numpy(),
        "name": master["name"].to_numpy(), "category": master["category"].to_numpy(),
        "on_hand": on_hand.astype(int), "lead_time_d": lead, "forecast_per_day": preds.mean(1),
        "days_of_cover": np.minimum(days_cover, 999), "lead_time_demand": d_L,
        "safety_stock": ss, "reorder_point": rop, "stockout_day": out_day,
        "status": status, "order_qty": order_qty.astype(int),
        "order_value": order_qty * master["unit_cost"].to_numpy(),
        "margin_at_risk": lost_margin,
    })
