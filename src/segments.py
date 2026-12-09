"""Demand segmentation: Syntetos-Boylan pattern classes and ABC-XYZ."""
from __future__ import annotations

import numpy as np
import pandas as pd


def demand_segments(S: np.ndarray, t_end: int, list_price: np.ndarray, window: int = 365) -> pd.DataFrame:
    """Segments using only data before ``t_end`` (so they can be used safely in a backtest)."""
    n = S.shape[0]
    w = S[:, max(0, t_end - window): t_end]
    nz = w > 0
    cnt = np.maximum(nz.sum(1), 1)
    adi = w.shape[1] / cnt
    mean_nz = (w * nz).sum(1) / cnt
    var_nz = (((w - mean_nz[:, None]) ** 2) * nz).sum(1) / cnt
    cv2 = var_nz / np.maximum(mean_nz ** 2, 1e-9)
    pattern = np.where(adi < 1.32, np.where(cv2 < 0.49, "Smooth", "Erratic"),
                       np.where(cv2 < 0.49, "Intermittent", "Lumpy"))

    rev = (S[:, t_end - 90: t_end] * list_price[:, None]).sum(1)
    order = np.argsort(-rev)
    share = np.cumsum(rev[order]) / max(rev.sum(), 1e-9)
    abc_sorted = np.where(share <= 0.70, "A", np.where(share <= 0.90, "B", "C"))
    abc = np.empty(n, dtype=object)
    abc[order] = abc_sorted

    wk = S[:, t_end - 182: t_end].reshape(n, 26, 7).sum(2)
    cov = wk.std(1) / np.maximum(wk.mean(1), 1e-9)
    xyz = np.where(cov <= 0.35, "X", np.where(cov <= 0.70, "Y", "Z"))

    return pd.DataFrame({"adi": adi, "cv2": cv2, "pattern": pattern, "abc": abc, "xyz": xyz,
                         "abc_xyz": [a + b for a, b in zip(abc, xyz)], "weekly_cov": cov})
