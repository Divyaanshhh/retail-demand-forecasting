"""ForecastEngine: trains the global LightGBM model and runs recursive 28-day forecasts.

* one **global** model across all SKUs (cross-learning for slow movers / new products)
* Tweedie objective (non-negative, zero-inflated counts)
* recursive multi-step forecasting with known-in-advance price / promo / calendar covariates
* what-if scenarios: override the promo plan or regular price and re-forecast
* per-forecast explanations from LightGBM's exact SHAP contributions (log scale)
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from .config import HORIZON, LGB_PARAMS, LGB_ROUNDS, MIN_HISTORY
from .features import (CATEGORICAL, FEATURES, GROUP_INDEX, GROUP_NAMES, FeatureBuilder,
                       build_training)
from .panel import Panel


@dataclass
class Scenario:
    """A what-if on the planned price / promotions inside the forecast window."""
    discount: float | None = None      # 0-0.6 -> sets a promo at this depth in the window
    start: int = 0                     # first forecast day offset (0-based, inclusive)
    end: int = HORIZON - 1             # last forecast day offset (inclusive)
    price_change: float = 0.0          # permanent regular-price change, e.g. +0.05


class ForecastEngine:
    def __init__(self, panel: Panel):
        self.p = panel

    # ---------------------------------------------------------------- training
    def fit(self, t_origin: int, rounds: int = LGB_ROUNDS, params: dict | None = None,
            verbose: bool = False) -> lgb.Booster:
        """Train on all target days strictly before ``t_origin`` (the first forecast day)."""
        p = self.p
        fb = FeatureBuilder(p.reg, p.disc, p.promo, p.cal, p.cat_code, p.tier_code)
        X, y = build_training(fb, p.S, MIN_HISTORY, t_origin)
        ds = lgb.Dataset(X, y, feature_name=FEATURES, categorical_feature=CATEGORICAL,
                         free_raw_data=True)
        prm = dict(LGB_PARAMS)
        if params:
            prm.update(params)
        return lgb.train(prm, ds, num_boost_round=rounds)

    # -------------------------------------------------------------- forecasting
    def forecast(self, model: lgb.Booster, t0: int, horizon: int = HORIZON, sel=None,
                 scenario: Scenario | None = None, explain: bool = False):
        """Recursive forecast of days t0 .. t0+horizon-1.

        Returns preds (n, H) and, if ``explain``, log-scale group contributions (n, H, G).
        """
        p = self.p
        sel = np.arange(p.n) if sel is None else np.asarray(sel)
        reg, disc, promo = p.reg[sel].copy(), p.disc[sel].copy(), p.promo[sel].copy()
        if scenario is not None:
            a, b = t0 + scenario.start, t0 + scenario.end + 1
            if scenario.price_change:
                reg[:, a:] = reg[:, a:] * (1 + scenario.price_change)
            if scenario.discount is not None:
                disc[:, a:b] = scenario.discount
                promo[:, a:b] = 1 if scenario.discount > 0 else 0
        fb = FeatureBuilder(reg, disc, promo, p.cal, p.cat_code[sel], p.tier_code[sel])

        n = len(sel)
        buf = np.zeros((n, t0 + horizon), dtype=np.float32)
        buf[:, :t0] = p.S[sel, :t0]
        contrib = np.zeros((n, horizon, len(GROUP_NAMES)), dtype=np.float32) if explain else None
        for h in range(horizon):
            X = fb.at(t0 + h, buf)
            buf[:, t0 + h] = model.predict(X, num_threads=2)
            if explain:
                c = model.predict(X, pred_contrib=True, num_threads=2)[:, :-1]
                for gi, g in enumerate(GROUP_NAMES):
                    contrib[:, h, gi] = c[:, GROUP_INDEX == g].sum(1)
        preds = buf[:, t0:]
        return (preds, contrib) if explain else preds

    # ----------------------------------------------------------------- revenue
    def money(self, preds: np.ndarray, t0: int, sel=None, scenario: Scenario | None = None):
        """Revenue and gross profit matrices for a forecast (respecting a scenario)."""
        p = self.p
        sel = np.arange(p.n) if sel is None else np.asarray(sel)
        H = preds.shape[1]
        reg = p.reg[sel, t0:t0 + H].copy()
        disc = p.disc[sel, t0:t0 + H].copy()
        if scenario is not None:
            if scenario.price_change:
                reg = reg * (1 + scenario.price_change)
            if scenario.discount is not None:
                disc[:, scenario.start:scenario.end + 1] = scenario.discount
        price = reg * (1 - disc)
        cost = p.master["unit_cost"].to_numpy()[sel][:, None]
        return preds * price, preds * (price - cost)
