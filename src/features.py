"""Feature engineering: lag, rolling-window, calendar, event and price/promo features.

All features for day ``t`` are computed only from information available before
``t`` (past sales) plus covariates that are known in advance (calendar, planned
price and promotions). The same code builds training rows and the features used
inside the recursive 28-day forecast, so there is no train/serve skew.
"""
from __future__ import annotations

import numpy as np

LAGS = (1, 2, 3, 7, 14, 21, 28)
ROLL_MEAN = (7, 14, 28, 56, 91)
WINDOW = 91

RECENT = (
    [f"lag_{k}" for k in LAGS]
    + [f"roll_mean_{k}" for k in ROLL_MEAN]
    + ["roll_std_7", "roll_std_28", "zero_frac_28", "days_since_sale", "dow_mean_4w",
       "ratio_7_28", "ratio_28_91", "dow_ratio"]
)
RHYTHM = ["dow", "dom", "is_weekend", "payday_week"]
SEASON = ["month", "weekofyear", "doy_sin", "doy_cos", "is_holiday", "event_id", "event_intensity",
          "days_to_event", "days_since_event"]
PRICE = ["discount", "promo", "promo_run", "promo_days_14", "days_since_promo", "reg_price_chg_90",
         "log_reg_price"]
PROFILE = ["category", "brand_tier"]

FEATURES = RECENT + RHYTHM + SEASON + PRICE + PROFILE
CATEGORICAL = ["dow", "month", "event_id", "category", "brand_tier"]
FIDX = {f: i for i, f in enumerate(FEATURES)}

GROUPS = {
    "Recent demand": RECENT,
    "Weekly & payday rhythm": RHYTHM,
    "Seasonality & festivals": SEASON,
    "Price & promotions": PRICE,
    "Product profile": PROFILE,
}
GROUP_NAMES = list(GROUPS.keys())
GROUP_INDEX = np.array([[g for g, cols in GROUPS.items() if f in cols][0] for f in FEATURES])


class FeatureBuilder:
    """Computes the feature matrix for one forecast day across a set of SKUs."""

    def __init__(self, reg, disc, promo, cal, cat_code, tier_code):
        self.reg, self.disc, self.promo = reg, disc, promo
        self.cat_code, self.tier_code = cat_code, tier_code
        self.c = {k: cal[k].to_numpy() for k in
                  ["dow", "dom", "month", "weekofyear", "is_weekend", "payday_week", "doy_sin", "doy_cos",
                   "is_holiday", "event_id", "event_intensity", "days_to_event", "days_since_event"]}

    def at(self, t: int, S: np.ndarray) -> np.ndarray:
        """Feature matrix (n_skus, n_features) for day index ``t``; uses S[:, :t] only."""
        n = S.shape[0]
        out = np.empty((n, len(FEATURES)), dtype=np.float32)
        w = S[:, t - WINDOW: t]
        j = FIDX

        for k in LAGS:
            out[:, j[f"lag_{k}"]] = S[:, t - k]
        means = {}
        for k in ROLL_MEAN:
            means[k] = w[:, -k:].mean(1)
            out[:, j[f"roll_mean_{k}"]] = means[k]
        out[:, j["roll_std_7"]] = w[:, -7:].std(1)
        out[:, j["roll_std_28"]] = w[:, -28:].std(1)
        out[:, j["zero_frac_28"]] = (w[:, -28:] == 0).mean(1)
        rev = (w > 0)[:, ::-1]
        out[:, j["days_since_sale"]] = np.where(rev.any(1), rev.argmax(1), WINDOW)
        dow4 = (S[:, t - 7] + S[:, t - 14] + S[:, t - 21] + S[:, t - 28]) / 4
        out[:, j["dow_mean_4w"]] = dow4
        out[:, j["ratio_7_28"]] = means[7] / (means[28] + 0.1)
        out[:, j["ratio_28_91"]] = means[28] / (means[91] + 0.1)
        out[:, j["dow_ratio"]] = dow4 / (means[28] + 0.1)

        for name in RHYTHM + SEASON:
            out[:, j[name]] = self.c[name][t]

        pr = self.promo[:, : t + 1]
        run = np.cumprod(pr[:, t - 9: t + 1][:, ::-1], axis=1).sum(1)
        pw = self.promo[:, t - 28: t][:, ::-1] > 0
        out[:, j["discount"]] = self.disc[:, t]
        out[:, j["promo"]] = self.promo[:, t]
        out[:, j["promo_run"]] = run
        out[:, j["promo_days_14"]] = self.promo[:, t - 14: t].sum(1)
        out[:, j["days_since_promo"]] = np.where(pw.any(1), pw.argmax(1) + 1, 29)
        out[:, j["reg_price_chg_90"]] = np.clip(self.reg[:, t] / self.reg[:, t - 90] - 1, -0.5, 0.5)
        out[:, j["log_reg_price"]] = np.log(self.reg[:, t])
        out[:, j["category"]] = self.cat_code
        out[:, j["brand_tier"]] = self.tier_code
        return out


def build_training(fb: FeatureBuilder, S: np.ndarray, t_start: int, t_end: int):
    """Stack features/targets for target days t in [t_start, t_end)."""
    n = S.shape[0]
    days = range(t_start, t_end)
    X = np.empty((len(days) * n, len(FEATURES)), dtype=np.float32)
    y = np.empty(len(days) * n, dtype=np.float32)
    for i, t in enumerate(days):
        X[i * n:(i + 1) * n] = fb.at(t, S)
        y[i * n:(i + 1) * n] = S[:, t]
    return X, y
