"""Central configuration: paths, horizon, categories and model settings."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = Path(os.environ.get("RDF_ART_DIR", ROOT / "artifacts"))

# ---- forecasting setup -------------------------------------------------------
HORIZON = 28                 # days ahead
N_SKUS = 3200                # "3,000+ products"
HISTORY_DAYS = 730           # two full years of daily history
END_DATE = "2026-12-08"      # last observed day (forecast starts the day after)
SEED = 42

# ---- backtest ------------------------------------------------------------------
N_FOLDS = 3                  # rolling-origin folds, each 28 days long
MIN_HISTORY = 91             # longest rolling window used by the features

# ---- LightGBM -------------------------------------------------------------------
LGB_PARAMS = dict(
    objective="tweedie",
    tweedie_variance_power=1.15,
    learning_rate=0.06,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.6,
    bagging_freq=1,
    lambda_l2=5.0,
    max_bin=127,
    num_threads=2,
    verbose=-1,
    seed=SEED,
)
LGB_ROUNDS = 350

# ---- ARIMA benchmark -------------------------------------------------------------
ARIMA_SAMPLE = 300           # SKUs (stratified) - ARIMA is fitted per series
ARIMA_ORDER = (1, 0, 1)
ARIMA_SEASONAL = (1, 1, 1, 7)
ARIMA_TRAIN_DAYS = 280

# ---- Conformal intervals -----------------------------------------------------------
INTERVAL_LEVEL = 0.80        # P10 - P90 band
PRED_BINS = [0.0, 0.5, 1.0, 2.0, 5.0, 15.0, 1e9]
H_BUCKETS = [(1, 7), (8, 14), (15, 21), (22, 28)]
SERVICE_LEVELS = [0.80, 0.90, 0.95, 0.975, 0.99]

# ---- Catalogue ---------------------------------------------------------------------
# name, share of SKUs, price range (INR), gross margin range, elasticity, weekly shape
CATEGORIES = {
    "Grocery & Staples": dict(share=0.20, price=(40, 600), margin=(0.10, 0.22), elasticity=-1.1,
                              dow=[0.93, 0.92, 0.94, 0.97, 1.05, 1.18, 1.21]),
    "Fresh & Dairy":     dict(share=0.14, price=(25, 350), margin=(0.12, 0.25), elasticity=-0.8,
                              dow=[0.95, 0.94, 0.96, 0.99, 1.05, 1.14, 1.17]),
    "Snacks & Beverages": dict(share=0.16, price=(20, 450), margin=(0.20, 0.38), elasticity=-1.6,
                               dow=[0.90, 0.90, 0.93, 0.98, 1.10, 1.20, 1.19]),
    "Personal Care":     dict(share=0.14, price=(60, 900), margin=(0.28, 0.45), elasticity=-1.4,
                              dow=[0.96, 0.95, 0.97, 1.00, 1.06, 1.10, 1.06]),
    "Home & Kitchen":    dict(share=0.14, price=(150, 3500), margin=(0.25, 0.42), elasticity=-1.8,
                              dow=[0.88, 0.88, 0.92, 0.97, 1.08, 1.27, 1.30]),
    "Electronics":       dict(share=0.08, price=(500, 25000), margin=(0.08, 0.20), elasticity=-2.4,
                              dow=[0.90, 0.91, 0.94, 1.00, 1.10, 1.17, 1.18]),
    "Apparel":           dict(share=0.10, price=(250, 4500), margin=(0.35, 0.55), elasticity=-2.1,
                              dow=[0.85, 0.86, 0.90, 0.96, 1.10, 1.28, 1.30]),
    "Toys & Seasonal":   dict(share=0.04, price=(120, 3000), margin=(0.30, 0.50), elasticity=-1.9,
                              dow=[0.84, 0.85, 0.90, 0.96, 1.08, 1.30, 1.32]),
}
CATEGORY_LIST = list(CATEGORIES.keys())

# Event lift by category (multiplier at the peak of the event window)
EVENT_LIFT = {
    "Diwali":        {"Grocery & Staples": 1.35, "Fresh & Dairy": 1.15, "Snacks & Beverages": 1.65,
                      "Personal Care": 1.35, "Home & Kitchen": 1.55, "Electronics": 1.90,
                      "Apparel": 1.80, "Toys & Seasonal": 1.55},
    "Holi":          {"Grocery & Staples": 1.15, "Fresh & Dairy": 1.20, "Snacks & Beverages": 1.55,
                      "Personal Care": 1.25, "Home & Kitchen": 1.05, "Electronics": 1.05,
                      "Apparel": 1.30, "Toys & Seasonal": 1.20},
    "Eid":           {"Grocery & Staples": 1.30, "Fresh & Dairy": 1.35, "Snacks & Beverages": 1.35,
                      "Personal Care": 1.25, "Home & Kitchen": 1.10, "Electronics": 1.10,
                      "Apparel": 1.55, "Toys & Seasonal": 1.20},
    "Raksha Bandhan": {"Grocery & Staples": 1.05, "Fresh & Dairy": 1.15, "Snacks & Beverages": 1.35,
                       "Personal Care": 1.35, "Home & Kitchen": 1.10, "Electronics": 1.15,
                       "Apparel": 1.35, "Toys & Seasonal": 1.45},
    "Ganesh Chaturthi": {"Grocery & Staples": 1.15, "Fresh & Dairy": 1.25, "Snacks & Beverages": 1.30,
                         "Personal Care": 1.05, "Home & Kitchen": 1.15, "Electronics": 1.05,
                         "Apparel": 1.10, "Toys & Seasonal": 1.15},
    "Dussehra":      {"Grocery & Staples": 1.15, "Fresh & Dairy": 1.10, "Snacks & Beverages": 1.30,
                      "Personal Care": 1.15, "Home & Kitchen": 1.25, "Electronics": 1.35,
                      "Apparel": 1.30, "Toys & Seasonal": 1.25},
    "Christmas":     {"Grocery & Staples": 1.10, "Fresh & Dairy": 1.15, "Snacks & Beverages": 1.45,
                      "Personal Care": 1.20, "Home & Kitchen": 1.15, "Electronics": 1.30,
                      "Apparel": 1.35, "Toys & Seasonal": 2.10},
    "New Year":      {"Grocery & Staples": 1.05, "Fresh & Dairy": 1.05, "Snacks & Beverages": 1.50,
                      "Personal Care": 1.10, "Home & Kitchen": 1.00, "Electronics": 1.10,
                      "Apparel": 1.15, "Toys & Seasonal": 1.10},
    "Republic Day Sale": {"Grocery & Staples": 1.05, "Fresh & Dairy": 1.00, "Snacks & Beverages": 1.10,
                          "Personal Care": 1.15, "Home & Kitchen": 1.30, "Electronics": 1.45,
                          "Apparel": 1.40, "Toys & Seasonal": 1.10},
}
EVENT_NAMES = ["None"] + list(EVENT_LIFT.keys())

# window before / after the event day over which the lift is felt
EVENT_WINDOW = {
    "Diwali": (12, 4), "Holi": (5, 1), "Eid": (6, 1), "Raksha Bandhan": (5, 1),
    "Ganesh Chaturthi": (5, 2), "Dussehra": (6, 2), "Christmas": (9, 2), "New Year": (5, 1),
    "Republic Day Sale": (4, 2),
}
