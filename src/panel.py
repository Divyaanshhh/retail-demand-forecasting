"""Load the parquet files into dense (SKU x day) arrays used by the engine."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calendar_utils import calendar_frame
from .config import CATEGORY_LIST, DATA_DIR, HORIZON


@dataclass
class Panel:
    master: pd.DataFrame
    dates: pd.DatetimeIndex          # history dates (T)
    future_dates: pd.DatetimeIndex   # forecast dates (H)
    S: np.ndarray                    # (N, T) units sold
    reg: np.ndarray                  # (N, T+H) regular (pre-discount) price
    disc: np.ndarray                 # (N, T+H) discount share 0-1
    promo: np.ndarray                # (N, T+H) promo flag
    cal: pd.DataFrame                # (T+H) calendar covariates
    cat_code: np.ndarray             # (N,)
    tier_code: np.ndarray            # (N,)

    @property
    def n(self) -> int:
        return self.S.shape[0]

    @property
    def T(self) -> int:
        return self.S.shape[1]

    @property
    def H(self) -> int:
        return len(self.future_dates)

    @property
    def all_dates(self) -> pd.DatetimeIndex:
        return self.dates.append(self.future_dates)


def _to_matrix(df: pd.DataFrame, col: str, n: int) -> np.ndarray:
    return df.sort_values(["sku_id", "date"])[col].to_numpy().reshape(n, -1)


def load_panel(data_dir=DATA_DIR) -> Panel:
    master = pd.read_parquet(data_dir / "sku_master.parquet").sort_values("sku_id").reset_index(drop=True)
    sales = pd.read_parquet(data_dir / "sales.parquet")
    plan = pd.read_parquet(data_dir / "future_plan.parquet")
    n = len(master)

    S = _to_matrix(sales, "units", n).astype(np.float32)
    dates = pd.DatetimeIndex(np.sort(sales["date"].unique()))
    fdates = pd.DatetimeIndex(np.sort(plan["date"].unique()))

    full = pd.concat([sales[["sku_id", "date", "price", "discount", "promo"]],
                      plan[["sku_id", "date", "price", "discount", "promo"]]], ignore_index=True)
    price = _to_matrix(full, "price", n).astype(np.float32)
    disc = _to_matrix(full, "discount", n).astype(np.float32)
    promo = _to_matrix(full, "promo", n).astype(np.int8)
    reg = (price / np.clip(1 - disc, 0.05, 1)).astype(np.float32)

    cal = calendar_frame(dates[0], fdates[-1])
    cat_code = master["category"].map({c: i for i, c in enumerate(CATEGORY_LIST)}).to_numpy()
    tier_code = master["brand_tier"].map({"Value": 0, "Mainstream": 1, "Premium": 2}).to_numpy()
    assert S.shape[1] == len(dates) and price.shape[1] == len(dates) + len(fdates) == len(cal)
    return Panel(master, dates, fdates, S, reg, disc, promo, cal, cat_code, tier_code)
