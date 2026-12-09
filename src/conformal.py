"""Distribution-free uncertainty: Mondrian split-conformal intervals + lead-time demand quantiles.

* ``MondrianConformal`` - daily SKU-level P10/P90 bands. Scores are variance-normalised
  residuals (y - yhat) / sqrt(yhat + 0.5); quantiles are calibrated separately for each
  (forecast-size bin x horizon bucket) cell, so slow movers and long horizons get wider,
  correctly-shaped bands. Calibrated on out-of-sample backtest residuals.
* ``LeadTimeQuantiles`` - empirical quantiles of *cumulative* demand error over L days,
  used for data-driven safety stock (no normal-distribution assumption).
"""
from __future__ import annotations

import json

import numpy as np

from .config import H_BUCKETS, INTERVAL_LEVEL, PRED_BINS, SERVICE_LEVELS

EPS = 0.5


def _hb(h: int) -> int:
    for i, (a, b) in enumerate(H_BUCKETS):
        if a <= h + 1 <= b:
            return i
    return len(H_BUCKETS) - 1


class MondrianConformal:
    def __init__(self, level: float = INTERVAL_LEVEL):
        self.level = level
        self.q_lo = None
        self.q_hi = None

    def fit(self, pred: np.ndarray, y: np.ndarray):
        a = (1 - self.level) / 2
        nb, nh = len(PRED_BINS) - 1, len(H_BUCKETS)
        s = (y - pred) / np.sqrt(pred + EPS)
        b = np.digitize(pred, PRED_BINS[1:-1])
        hb = np.broadcast_to(np.array([_hb(h) for h in range(pred.shape[1])]), pred.shape)
        self.q_lo, self.q_hi = np.zeros((nb, nh)), np.zeros((nb, nh))
        for j in range(nh):
            sj = s[hb == j]
            glo, ghi = np.quantile(sj, a), np.quantile(sj, 1 - a)
            for i in range(nb):
                m = (b == i) & (hb == j)
                if m.sum() >= 300:
                    self.q_lo[i, j], self.q_hi[i, j] = np.quantile(s[m], a), np.quantile(s[m], 1 - a)
                else:
                    self.q_lo[i, j], self.q_hi[i, j] = glo, ghi
        return self

    def interval(self, pred: np.ndarray):
        b = np.digitize(pred, PRED_BINS[1:-1])
        hb = np.broadcast_to(np.array([_hb(h) for h in range(pred.shape[1])]), pred.shape)
        sc = np.sqrt(pred + EPS)
        lo = np.maximum(pred + self.q_lo[b, hb] * sc, 0)
        hi = np.maximum(pred + self.q_hi[b, hb] * sc, lo)
        return lo, hi

    def coverage(self, pred, y):
        lo, hi = self.interval(pred)
        return float(((y >= lo) & (y <= hi)).mean()), float((hi - lo).mean())

    def to_dict(self):
        return {"level": self.level, "q_lo": self.q_lo.tolist(), "q_hi": self.q_hi.tolist()}

    @classmethod
    def from_dict(cls, d):
        o = cls(d["level"])
        o.q_lo, o.q_hi = np.array(d["q_lo"]), np.array(d["q_hi"])
        return o


LT_BINS = [0.0, 10.0, 60.0, 1e12]      # by expected cumulative demand over the lead time


class LeadTimeQuantiles:
    """q[level][bin][L-1]: quantile of (actual - forecast) / sqrt(forecast + 1) over L days."""

    def __init__(self):
        self.table = None   # (n_levels, n_bins, H)

    def fit(self, pred: np.ndarray, y: np.ndarray):
        cp, cy = np.cumsum(pred, 1), np.cumsum(y, 1)
        z = (cy - cp) / np.sqrt(cp + 1)
        H = pred.shape[1]
        nb = len(LT_BINS) - 1
        self.table = np.zeros((len(SERVICE_LEVELS), nb, H))
        for L in range(H):
            b = np.digitize(cp[:, L], LT_BINS[1:-1])
            for i in range(nb):
                m = b == i
                zz = z[m, L] if m.sum() >= 150 else z[:, L]
                self.table[:, i, L] = np.quantile(zz, SERVICE_LEVELS)
        # enforce monotone in service level and make smooth in L (moving average over 3 days)
        self.table = np.maximum.accumulate(self.table, axis=0)
        k = np.ones(3) / 3
        for a in range(self.table.shape[0]):
            for i in range(nb):
                r = np.pad(self.table[a, i], 1, mode="edge")
                self.table[a, i] = np.convolve(r, k, mode="valid")
        return self

    def cum_quantile(self, pred: np.ndarray, level: float) -> np.ndarray:
        """Cumulative-demand quantile curve (n, H) at the given service level."""
        a = SERVICE_LEVELS.index(level)
        cp = np.cumsum(pred, 1)
        b = np.digitize(cp, LT_BINS[1:-1])
        L = np.broadcast_to(np.arange(pred.shape[1]), pred.shape)
        z = self.table[a][b, L]
        return np.maximum(cp + z * np.sqrt(cp + 1), cp)

    def to_dict(self):
        return {"levels": SERVICE_LEVELS, "table": self.table.tolist()}

    @classmethod
    def from_dict(cls, d):
        o = cls()
        o.table = np.array(d["table"])
        return o


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)


def load_json(path):
    with open(path) as f:
        return json.load(f)
