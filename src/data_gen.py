"""Synthetic retail data generator (3,200 SKUs x 2 years of daily sales).

The data is *synthetic but realistic*: intermittent slow movers, weekly and
yearly seasonality, Indian festival lifts, price elasticity, promotions with
post-promo dips, payday effect, new-product ramp-ups and random demand shocks.
Because the data-generating process is known, the forecasting model's learning
can be audited (e.g. does it recover the elasticity?).

Run:  python -m src.data_gen
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar_utils import calendar_frame
from .config import (CATEGORIES, CATEGORY_LIST, DATA_DIR, END_DATE, EVENT_LIFT, EVENT_NAMES,
                     HISTORY_DAYS, HORIZON, N_SKUS, SEED)

NOUNS = {
    "Grocery & Staples": ["Basmati Rice", "Whole Wheat Atta", "Toor Dal", "Sunflower Oil", "Iodised Salt",
                          "Sugar", "Masoor Dal", "Poha", "Mustard Oil", "Besan", "Rajma", "Chana Dal"],
    "Fresh & Dairy": ["Full Cream Milk", "Greek Yogurt", "Paneer", "Salted Butter", "Cheese Slices",
                      "Farm Eggs", "Curd", "Lassi", "Fresh Cream", "Ghee", "Tofu", "Buttermilk"],
    "Snacks & Beverages": ["Masala Chips", "Cola", "Mixed Namkeen", "Green Tea", "Instant Coffee",
                           "Cream Biscuits", "Fruit Juice", "Energy Drink", "Roasted Peanuts",
                           "Dark Chocolate", "Instant Noodles", "Soda Water"],
    "Personal Care": ["Herbal Shampoo", "Face Wash", "Body Lotion", "Toothpaste", "Sunscreen SPF 50",
                      "Hair Oil", "Deodorant", "Hand Wash", "Beard Oil", "Lip Balm", "Soap Bar", "Face Serum"],
    "Home & Kitchen": ["Non-stick Pan", "Pressure Cooker", "Water Bottle", "Storage Container Set",
                       "Dinner Set", "Mixer Grinder", "Bedsheet Set", "Cotton Towel", "LED Bulb Pack",
                       "Kettle", "Lunch Box", "Cleaning Mop"],
    "Electronics": ["Bluetooth Earbuds", "Power Bank", "Smart Watch", "Wireless Mouse", "USB-C Cable",
                    "Bluetooth Speaker", "Phone Case", "Webcam", "Fast Charger", "Trimmer",
                    "Air Fryer", "Table Fan"],
    "Apparel": ["Cotton T-Shirt", "Slim Fit Jeans", "Kurta", "Hoodie", "Running Shoes", "Formal Shirt",
                "Winter Jacket", "Leggings", "Sports Socks", "Cap", "Track Pants", "Saree"],
    "Toys & Seasonal": ["Building Blocks", "Remote Car", "Board Game", "Soft Toy", "Puzzle Set",
                        "Art Kit", "Gift Hamper", "Festive Lights", "Gift Wrap Pack", "Doll House",
                        "Water Gun", "Rangoli Kit"],
}
SIZES = ["Mini", "Regular", "Family Pack", "Value Pack", "Large", "Twin Pack"]
TIERS = ["Value", "Mainstream", "Premium"]
TIER_PRICE = np.array([0.8, 1.0, 1.35])
TIER_ELAST = np.array([1.15, 1.0, 0.8])
TIER_RATE = np.array([1.25, 1.0, 0.6])
CAT_RATE = {"Grocery & Staples": 1.3, "Fresh & Dairy": 1.8, "Snacks & Beverages": 1.4,
            "Personal Care": 0.9, "Home & Kitchen": 0.55, "Electronics": 0.35, "Apparel": 0.5,
            "Toys & Seasonal": 0.4}
SEASON = {  # amplitude, peak day-of-year
    "Grocery & Staples": (0.04, 300), "Fresh & Dairy": (0.05, 150), "Snacks & Beverages": (0.20, 145),
    "Personal Care": (0.08, 20), "Home & Kitchen": (0.10, 300), "Electronics": (0.15, 140),
    "Apparel": (0.18, 335), "Toys & Seasonal": (0.10, 345),
}
LEAD = {"Grocery & Staples": [3, 5, 7], "Fresh & Dairy": [1, 2, 3], "Snacks & Beverages": [3, 5, 7],
        "Personal Care": [5, 7, 10], "Home & Kitchen": [7, 10, 14], "Electronics": [10, 14, 21],
        "Apparel": [10, 14, 21], "Toys & Seasonal": [7, 10, 14]}


def _shift_right(a: np.ndarray, k: int, fill=0):
    out = np.full_like(a, fill)
    if k < a.shape[1]:
        out[:, k:] = a[:, : a.shape[1] - k]
    return out


def generate(n_skus: int = N_SKUS, days: int = HISTORY_DAYS, end: str = END_DATE,
             horizon: int = HORIZON, seed: int = SEED):
    rng = np.random.default_rng(seed)
    hist_dates = pd.date_range(end=end, periods=days, freq="D")
    all_dates = pd.date_range(hist_dates[0], periods=days + horizon, freq="D")
    T = days + horizon
    cal = calendar_frame(all_dates[0], all_dates[-1])

    # ---------------- catalogue --------------------------------------------------
    cats = np.concatenate([[c] * int(round(CATEGORIES[c]["share"] * n_skus)) for c in CATEGORY_LIST])
    cats = np.resize(cats, n_skus)
    rng.shuffle(cats)
    cat_idx = np.array([CATEGORY_LIST.index(c) for c in cats])
    tier = rng.choice(3, size=n_skus, p=[0.3, 0.5, 0.2])

    price = np.zeros(n_skus)
    margin = np.zeros(n_skus)
    elast = np.zeros(n_skus)
    for ci, c in enumerate(CATEGORY_LIST):
        m = cat_idx == ci
        lo, hi = CATEGORIES[c]["price"]
        p = np.exp(rng.uniform(np.log(lo), np.log(hi), m.sum())) * TIER_PRICE[tier[m]]
        p = np.where(p >= 100, np.round(p / 10) * 10 - 1, np.round(p))
        price[m] = p
        margin[m] = rng.uniform(*CATEGORIES[c]["margin"], m.sum())
        elast[m] = CATEGORIES[c]["elasticity"] * TIER_ELAST[tier[m]] * rng.uniform(0.8, 1.2, m.sum())
    cost = np.round(price * (1 - margin), 2)

    # demand speed: 35% slow (intermittent), 45% medium, 20% fast
    speed = rng.choice(3, size=n_skus, p=[0.35, 0.45, 0.20])
    base = np.where(speed == 0, np.exp(rng.normal(np.log(0.45), 0.5, n_skus)),
                    np.where(speed == 1, np.exp(rng.normal(np.log(3.2), 0.5, n_skus)),
                             np.exp(rng.normal(np.log(16.0), 0.55, n_skus))))
    base = base * np.array([CAT_RATE[c] for c in cats]) * TIER_RATE[tier]
    base = np.clip(base, 0.08, 120)

    # names
    names, codes = [], []
    for i in range(n_skus):
        noun = rng.choice(NOUNS[cats[i]])
        size = rng.choice(SIZES)
        names.append(f"{TIERS[tier[i]]} {noun} - {size}")
        codes.append(f"{cats[i][:2].upper().replace(' ', '').replace('&', 'X')}-{i:04d}")

    # ---------------- demand components ----------------------------------------------
    dow = cal["dow"].values
    doy = pd.DatetimeIndex(cal["date"]).dayofyear.values
    t_idx = np.arange(T)

    # weekly pattern
    dow_shape = np.array([CATEGORIES[c]["dow"] for c in CATEGORY_LIST])[cat_idx]       # (N,7)
    dow_shape = dow_shape * np.exp(rng.normal(0, 0.06, (n_skus, 7)))
    dow_shape = dow_shape / dow_shape.mean(1, keepdims=True)
    weekly = dow_shape[:, dow]                                                      # (N,T)

    # yearly pattern
    amp = np.array([SEASON[c][0] for c in cats]) * rng.uniform(0.5, 1.5, n_skus)
    peak = np.array([SEASON[c][1] for c in cats]) + rng.normal(0, 15, n_skus)
    yearly = 1 + amp[:, None] * np.cos(2 * np.pi * (doy[None, :] - peak[:, None]) / 365.25)

    # trend
    g = np.clip(rng.normal(0.08, 0.12, n_skus), -0.35, 0.5)
    trend = np.exp(g[:, None] * (t_idx[None, :] - days / 2) / 365)

    # new-product ramp-up (8% of SKUs launched during the history)
    launch = np.where(rng.random(n_skus) < 0.08, rng.integers(10, 450, n_skus), -10_000)
    ramp = np.clip((t_idx[None, :] - launch[:, None]) / 45, 0, 1) ** 0.7
    ramp = np.where(launch[:, None] < -9_999, 1.0, ramp)

    # events (category x event lift, SKU-level responsiveness)
    ev_id, ev_w = cal["event_id"].values, cal["event_intensity"].values
    lift_cat = np.ones((len(CATEGORY_LIST), T))
    for ci, c in enumerate(CATEGORY_LIST):
        for ei, ename in enumerate(EVENT_NAMES[1:], start=1):
            m = ev_id == ei
            lift_cat[ci, m] = 1 + (EVENT_LIFT[ename][c] - 1) * ev_w[m]
    resp = rng.uniform(0.6, 1.4, n_skus)
    event = lift_cat[cat_idx] ** resp[:, None]

    payday = 1 + 0.06 * cal["payday_week"].values[None, :]

    # ---------------- price & promotions ------------------------------------------------
    jump = (rng.random((n_skus, T)) < 1.2 / 365) * rng.uniform(0.03, 0.08, (n_skus, T))
    reg_price = price[:, None] * np.cumprod(1 + jump, axis=1) * (1 + 0.04 * t_idx[None, :] / 365)

    p_start = rng.uniform(2, 9, n_skus) / 365
    starts = rng.random((n_skus, T)) < p_start[:, None]
    dur = rng.integers(3, 11, (n_skus, T))
    depth = rng.choice([0.10, 0.15, 0.20, 0.25, 0.30, 0.40], size=(n_skus, T),
                       p=[0.2, 0.25, 0.25, 0.15, 0.1, 0.05])
    disc = np.zeros((n_skus, T))
    for k in range(10):
        m = starts & (dur > k)
        disc[:, k:] = np.maximum(disc[:, k:], np.where(m[:, : T - k], depth[:, : T - k], 0))
    # event-wide sales
    sale_events = [EVENT_NAMES.index(e) for e in ("Diwali", "Christmas", "Republic Day Sale")]
    sale_day = np.isin(ev_id, sale_events) & (ev_w > 0.35)
    participate = rng.random(n_skus) < 0.6
    ev_depth = rng.choice([0.10, 0.15, 0.20, 0.25], n_skus)
    disc = np.maximum(disc, (participate * ev_depth)[:, None] * sale_day[None, :])
    promo = (disc > 0).astype(np.int8)
    sell_price = np.round(reg_price * (1 - disc), 2)

    # price effect + promo display lift + post-promo dip
    price_eff = np.exp(elast[:, None] * np.log(sell_price / price[:, None]))
    display = 1 + promo * rng.uniform(0.05, 0.20, n_skus)[:, None]
    c = np.cumsum(promo, axis=1)
    prior5 = c - _shift_right(c, 5)               # promo days in the last 5 days (incl. today)
    prior5 = _shift_right(prior5, 1)
    dip = np.where((prior5 > 0) & (promo == 0), 0.92, 1.0)

    # random demand shocks (3% of SKUs, 10-20 days of 1.5-3x)
    shock = np.ones((n_skus, T))
    for i in np.where(rng.random(n_skus) < 0.03)[0]:
        s = rng.integers(30, days - 20)
        shock[i, s: s + rng.integers(10, 21)] = rng.uniform(1.5, 3.0)

    mu = (base[:, None] * weekly * yearly * trend * ramp * event * payday * price_eff
          * display * dip * shock)
    k = rng.uniform(3, 20, n_skus)[:, None]
    lam = mu * rng.gamma(k, 1 / k, size=(n_skus, T))
    units = rng.poisson(lam).astype(np.int32)

    # ---------------- tables -----------------------------------------------------------
    H = days
    recent = units[:, H - 28: H].mean(1)
    cover = np.exp(rng.normal(np.log(26), 0.60, n_skus))
    on_hand = np.round(recent * cover).astype(int)
    lead = np.array([rng.choice(LEAD[c]) for c in cats])
    master = pd.DataFrame({
        "sku_id": np.arange(n_skus, dtype=np.int32), "sku_code": codes, "name": names,
        "category": cats, "brand_tier": [TIERS[t] for t in tier],
        "list_price": np.round(price, 2), "unit_cost": cost,
        "lead_time_days": lead.astype(np.int16), "on_hand_units": on_hand.astype(np.int32),
        "true_elasticity": np.round(elast, 3),     # kept to audit the model (not a feature)
    })

    def frame(sl: slice, with_units: bool):
        d = all_dates[sl]
        n = len(d)
        df = pd.DataFrame({
            "sku_id": np.repeat(np.arange(n_skus, dtype=np.int32), n),
            "date": np.tile(d.values, n_skus),
            "price": sell_price[:, sl].reshape(-1).astype(np.float32),
            "discount": disc[:, sl].reshape(-1).astype(np.float32),
            "promo": promo[:, sl].reshape(-1).astype(np.int8),
        })
        if with_units:
            df.insert(2, "units", units[:, sl].reshape(-1))
        return df

    sales = frame(slice(0, days), True)
    plan = frame(slice(days, T), False)
    return master, sales, plan


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    master, sales, plan = generate()
    master.to_parquet(DATA_DIR / "sku_master.parquet", index=False)
    sales.to_parquet(DATA_DIR / "sales.parquet", index=False, compression="zstd")
    plan.to_parquet(DATA_DIR / "future_plan.parquet", index=False)
    print(f"SKUs: {len(master):,} | sales rows: {len(sales):,} | "
          f"{sales.date.min().date()} -> {sales.date.max().date()}")
    print(f"zero-sales share: {(sales.units == 0).mean():.1%} | mean units/day: {sales.units.mean():.2f}")


if __name__ == "__main__":
    main()
