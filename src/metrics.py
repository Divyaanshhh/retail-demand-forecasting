"""Accuracy metrics and group breakdowns."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y, f) -> float:
    return float(np.abs(y - f).mean())


def rmse(y, f) -> float:
    return float(np.sqrt(((y - f) ** 2).mean()))


def wape(y, f) -> float:
    return float(np.abs(y - f).sum() / max(y.sum(), 1e-9))


def bias(y, f) -> float:
    """Signed bias as a share of actual volume (+ = over-forecast)."""
    return float((f.sum() - y.sum()) / max(y.sum(), 1e-9))


def lift(model_mae: float, base_mae: float) -> float:
    """% reduction in MAE vs a baseline (positive = better than baseline)."""
    return 1 - model_mae / base_mae


def summarize(y: np.ndarray, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, f in preds.items():
        rows.append(dict(model=name, MAE=mae(y, f), RMSE=rmse(y, f), WAPE=wape(y, f), Bias=bias(y, f)))
    df = pd.DataFrame(rows)
    base = df.loc[df.model == "Seasonal naive", "MAE"].iloc[0]
    df["MAE vs seasonal naive"] = 1 - df["MAE"] / base
    return df


def by_group(y, preds: dict[str, np.ndarray], labels: np.ndarray, label_name: str, n_folds: int = 1) -> pd.DataFrame:
    rows = []
    for g in pd.unique(labels):
        m = labels == g
        r = {label_name: g, "skus": int(m.sum() // n_folds), "avg_units_per_day": float(y[m].mean())}
        for name, f in preds.items():
            r[f"MAE {name}"] = mae(y[m], f[m])
        r["MAE lift vs seasonal naive"] = 1 - r["MAE LightGBM"] / r["MAE Seasonal naive"]
        r["WAPE LightGBM"] = wape(y[m], preds["LightGBM"][m])
        r["Bias LightGBM"] = bias(y[m], preds["LightGBM"][m])
        rows.append(r)
    return pd.DataFrame(rows).sort_values(label_name).reset_index(drop=True)


def by_horizon(y, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for h in range(y.shape[1]):
        r = {"horizon": h + 1}
        for name, f in preds.items():
            r[name] = mae(y[:, h], f[:, h])
        rows.append(r)
    return pd.DataFrame(rows)
