"""Benchmark forecasters: seasonal naive, 4-week weekday average, moving average and SARIMAX."""
from __future__ import annotations

import warnings

import numpy as np

from .config import ARIMA_ORDER, ARIMA_SEASONAL, ARIMA_TRAIN_DAYS


def seasonal_naive(S: np.ndarray, t0: int, H: int) -> np.ndarray:
    """Same weekday last week (period 7) - the baseline quoted on the resume."""
    return np.stack([S[:, t0 - 7 + (h % 7)] for h in range(H)], axis=1)


def weekday_average(S: np.ndarray, t0: int, H: int, weeks: int = 4) -> np.ndarray:
    """Average of the same weekday over the last ``weeks`` weeks - a much tougher baseline."""
    out = []
    for h in range(H):
        out.append(np.mean([S[:, t0 - 7 * k + (h % 7)] for k in range(1, weeks + 1)], axis=0))
    return np.stack(out, axis=1)


def moving_average(S: np.ndarray, t0: int, H: int, window: int = 28) -> np.ndarray:
    m = S[:, t0 - window: t0].mean(1, keepdims=True)
    return np.repeat(m, H, axis=1)


def _fit_one(y, X_hist, X_fut, H):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mod = SARIMAX(y, exog=X_hist, order=ARIMA_ORDER, seasonal_order=ARIMA_SEASONAL,
                          enforce_stationarity=False, enforce_invertibility=False)
            res = mod.fit(disp=False, maxiter=40, method="lbfgs")
            fc = np.asarray(res.forecast(H, exog=X_fut))
            if not np.all(np.isfinite(fc)):
                raise ValueError("non-finite")
            return np.clip(fc, 0, None)
        except Exception:
            # graceful fallback: seasonal naive for series where the optimiser fails
            return np.array([y[-7 + (h % 7)] for h in range(H)], dtype=float)


def arima_forecasts(panel, t0: int, H: int, sku_idx: np.ndarray, n_jobs: int = 2) -> np.ndarray:
    """SARIMAX(1,0,1)(1,1,1,7) per series with discount + festival intensity regressors."""
    from joblib import Parallel, delayed
    cal_int = panel.cal["event_intensity"].to_numpy()
    a = t0 - ARIMA_TRAIN_DAYS
    jobs = []
    for i in sku_idx:
        Xh = np.column_stack([panel.disc[i, a:t0], cal_int[a:t0]])
        Xf = np.column_stack([panel.disc[i, t0:t0 + H], cal_int[t0:t0 + H]])
        jobs.append(delayed(_fit_one)(panel.S[i, a:t0].astype(float), Xh, Xf, H))
    res = Parallel(n_jobs=n_jobs)(jobs)
    return np.vstack(res)
