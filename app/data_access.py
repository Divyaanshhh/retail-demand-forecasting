"""Cached loaders: the app reads precomputed artifacts and keeps the model in memory for what-if runs."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ART_DIR, CATEGORY_LIST, HORIZON  # noqa: E402
from src.conformal import LeadTimeQuantiles, MondrianConformal, load_json  # noqa: E402
from src.engine import ForecastEngine  # noqa: E402
from src.features import GROUP_NAMES  # noqa: E402
from src.panel import Panel, load_panel  # noqa: E402


def artifacts_ready() -> bool:
    return all((ART_DIR / f).exists() for f in ["model.txt", "forecast.parquet", "summary.json"]) and \
        (ROOT / "data" / "sales.parquet").exists()


@dataclass
class Bundle:
    panel: Panel
    engine: ForecastEngine
    model: lgb.Booster
    summary: dict
    conf: MondrianConformal
    lt: LeadTimeQuantiles
    bands: dict
    sku: pd.DataFrame
    preds: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    snaive: np.ndarray
    arima: np.ndarray
    price: np.ndarray
    rev: np.ndarray
    profit: np.ndarray
    drivers: np.ndarray
    hist_cat: pd.DataFrame
    fdates: pd.DatetimeIndex

    @property
    def T(self) -> int:
        return self.panel.T

    def label(self, i: int) -> str:
        r = self.sku.iloc[i]
        return f"{r.sku_code} · {r['name']}"


def _mat(df: pd.DataFrame, col: str, n: int) -> np.ndarray:
    return df[col].to_numpy().reshape(n, -1)


@st.cache_resource(show_spinner="Loading forecasting engine…")
def load() -> Bundle:
    panel = load_panel()
    n = panel.n
    fc = pd.read_parquet(ART_DIR / "forecast.parquet").sort_values(["sku_id", "h"])
    dr = pd.read_parquet(ART_DIR / "drivers.parquet").sort_values(["sku_id", "date"])
    drivers = np.stack([_mat(dr, g, n) for g in GROUP_NAMES], axis=2)
    sku = pd.read_parquet(ART_DIR / "sku_table.parquet").sort_values("sku_id").reset_index(drop=True)
    return Bundle(
        panel=panel, engine=ForecastEngine(panel), model=lgb.Booster(model_file=str(ART_DIR / "model.txt")),
        summary=json.loads((ART_DIR / "summary.json").read_text()),
        conf=MondrianConformal.from_dict(load_json(ART_DIR / "conformal.json")),
        lt=LeadTimeQuantiles.from_dict(load_json(ART_DIR / "leadtime.json")),
        bands=load_json(ART_DIR / "aggbands.json"), sku=sku,
        preds=_mat(fc, "yhat", n), lo=_mat(fc, "p10", n), hi=_mat(fc, "p90", n),
        snaive=_mat(fc, "snaive", n), arima=_mat(fc, "arima", n), price=_mat(fc, "price", n),
        rev=_mat(fc, "revenue", n), profit=_mat(fc, "profit", n), drivers=drivers,
        hist_cat=pd.read_parquet(ART_DIR / "history_by_category.parquet"), fdates=panel.future_dates,
    )


@st.cache_data(show_spinner=False)
def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(ART_DIR / name)


@st.cache_data(show_spinner=False)
def read_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(ART_DIR / name)


@st.cache_data(show_spinner=False)
def backtest_for(sku_id: int) -> pd.DataFrame:
    df = pd.read_parquet(ART_DIR / "backtest_last_fold.parquet", filters=[("sku_id", "==", int(sku_id))])
    return df.sort_values("h").reset_index(drop=True)


def category_mask(b: Bundle, category: str) -> np.ndarray:
    if category == "All categories":
        return np.ones(b.panel.n, dtype=bool)
    return (b.sku["category"] == category).to_numpy()


__all__ = ["Bundle", "load", "read_csv", "read_parquet", "backtest_for", "category_mask",
           "artifacts_ready", "CATEGORY_LIST", "HORIZON"]
