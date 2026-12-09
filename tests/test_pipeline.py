"""Fast sanity tests. Run:  python -m pytest -q   (needs data/ and artifacts/ from `python -m src.train`)"""
import numpy as np
import pytest

from src.baselines import seasonal_naive, weekday_average
from src.config import ART_DIR, DATA_DIR, HORIZON
from src.conformal import LeadTimeQuantiles, MondrianConformal
from src.features import FEATURES, FeatureBuilder
from src.panel import load_panel

pytestmark = pytest.mark.skipif(not (DATA_DIR / "sales.parquet").exists(), reason="run src.data_gen first")


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def test_panel_shapes(panel):
    assert panel.n >= 3000
    assert panel.S.shape[1] == len(panel.dates)
    assert panel.reg.shape[1] == panel.T + HORIZON
    assert (panel.S >= 0).all()


def test_features_use_only_the_past(panel):
    """Changing today's and future sales must not change today's features."""
    fb = FeatureBuilder(panel.reg, panel.disc, panel.promo, panel.cal, panel.cat_code, panel.tier_code)
    t = 400
    a = fb.at(t, panel.S)
    S2 = panel.S.copy()
    S2[:, t:] += 1000
    b = fb.at(t, S2)
    assert a.shape == (panel.n, len(FEATURES))
    assert np.array_equal(a, b)


def test_seasonal_naive_is_last_weeks_value(panel):
    t0 = panel.T - 28
    sn = seasonal_naive(panel.S, t0, 28)
    assert np.array_equal(sn[:, 0], panel.S[:, t0 - 7])
    assert np.array_equal(sn[:, 7], panel.S[:, t0 - 7])
    assert weekday_average(panel.S, t0, 28).shape == (panel.n, 28)


def test_conformal_interval_ordering():
    rng = np.random.default_rng(0)
    pred = rng.gamma(2, 2, (2000, 28))
    y = rng.poisson(pred)
    c = MondrianConformal().fit(pred, y)
    lo, hi = c.interval(pred)
    assert (lo <= pred + 1e-6).mean() > 0.99 and (hi >= lo).all()
    cov, _ = c.coverage(pred, y)
    assert 0.72 < cov < 0.88
    lt = LeadTimeQuantiles().fit(pred, y)
    assert (lt.cum_quantile(pred, 0.95) >= np.cumsum(pred, 1) - 1e-6).all()


@pytest.mark.skipif(not (ART_DIR / "model.txt").exists(), reason="run src.train first")
def test_model_beats_seasonal_naive():
    import json
    s = json.loads((ART_DIR / "summary.json").read_text())
    assert s["lift_vs_seasonal_naive"] > 0.10
