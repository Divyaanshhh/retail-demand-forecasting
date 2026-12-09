"""End-to-end pipeline: data -> rolling-origin backtest -> final model -> artifacts.

    python -m src.train            # full run (~10 min on 2 CPU cores)
    python -m src.train --fast     # smoke test (~2 min)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import data_gen, metrics as M
from .baselines import arima_forecasts, moving_average, seasonal_naive, weekday_average
from .config import (ARIMA_SAMPLE, ART_DIR, CATEGORY_LIST, DATA_DIR, HORIZON, LGB_ROUNDS, N_FOLDS,
                     SEED, SERVICE_LEVELS)
from .conformal import LeadTimeQuantiles, MondrianConformal, save_json
from .engine import ForecastEngine, Scenario
from .features import FEATURES, GROUP_INDEX
from .panel import load_panel
from .segments import demand_segments

T0 = time.time()


def log(msg: str):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def stratified_sample(master: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = []
    for _, g in master.groupby("category"):
        take = max(2, int(round(k * len(g) / len(master))))
        idx.extend(rng.choice(g.index.to_numpy(), size=min(take, len(g)), replace=False))
    return np.sort(np.array(idx))


def main(fast: bool = False):
    ART_DIR.mkdir(parents=True, exist_ok=True)
    if not (DATA_DIR / "sales.parquet").exists():
        data_gen.main()
    panel = load_panel()
    eng = ForecastEngine(panel)
    T, H, n = panel.T, HORIZON, panel.n
    rounds = 40 if fast else LGB_ROUNDS
    arima_k = 24 if fast else ARIMA_SAMPLE
    sample = stratified_sample(panel.master, arima_k, SEED)
    log(f"panel: {n:,} SKUs x {T} days | LightGBM rounds={rounds} | ARIMA sample={len(sample)}")

    # ------------------------------------------------------------- rolling-origin backtest
    folds = []
    for f in range(N_FOLDS):
        t0 = T - H * (N_FOLDS - f)
        log(f"fold {f + 1}/{N_FOLDS}: origin {panel.dates[t0].date()} - training")
        model = eng.fit(t0, rounds)
        pred = eng.forecast(model, t0)
        arima = np.full((n, H), np.nan, dtype=np.float32)
        arima[sample] = arima_forecasts(panel, t0, H, sample)
        folds.append(dict(t0=t0, y=panel.S[:, t0:t0 + H], LightGBM=pred,
                          **{"Seasonal naive": seasonal_naive(panel.S, t0, H),
                             "Weekday avg (4w)": weekday_average(panel.S, t0, H),
                             "Moving avg (28d)": moving_average(panel.S, t0, H),
                             "ARIMA": arima}))
        r = M.summarize(folds[-1]["y"], {k: folds[-1][k] for k in
                                         ["Seasonal naive", "Weekday avg (4w)", "Moving avg (28d)", "LightGBM"]})
        log(f"  MAE: " + " | ".join(f"{a}={b:.3f}" for a, b in zip(r.model, r.MAE))
            + f" | lift vs naive {r.loc[r.model == 'LightGBM', 'MAE vs seasonal naive'].iloc[0]:.1%}")

    MODELS = ["Seasonal naive", "Weekday avg (4w)", "Moving avg (28d)", "LightGBM"]
    y_all = np.concatenate([f["y"] for f in folds])
    P = {m: np.concatenate([f[m] for f in folds]) for m in MODELS + ["ARIMA"]}

    # per-fold and pooled summary
    fold_rows = []
    for i, f in enumerate(folds):
        s = M.summarize(f["y"], {m: f[m] for m in MODELS})
        s.insert(0, "fold", i + 1)
        s.insert(1, "origin", str(panel.dates[f["t0"]].date()))
        fold_rows.append(s)
    fold_df = pd.concat(fold_rows, ignore_index=True)
    pooled = M.summarize(y_all, {m: P[m] for m in MODELS})

    # ARIMA comparison on the stratified subset
    sub = np.concatenate([sample + i * n for i in range(N_FOLDS)])
    arima_cmp = M.summarize(y_all[sub], {m: P[m][sub] for m in ["Seasonal naive", "Weekday avg (4w)",
                                                                 "Moving avg (28d)", "ARIMA", "LightGBM"]})

    # breakdowns (segments built from data before the first fold -> no leakage)
    seg_bt = demand_segments(panel.S, T - H * N_FOLDS, panel.master["list_price"].to_numpy())
    rep = lambda a: np.tile(np.asarray(a), N_FOLDS)
    by_cat = M.by_group(y_all, {m: P[m] for m in MODELS}, rep(panel.master["category"]), "category", N_FOLDS)
    by_pat = M.by_group(y_all, {m: P[m] for m in MODELS}, rep(seg_bt["pattern"]), "pattern", N_FOLDS)
    by_abc = M.by_group(y_all, {m: P[m] for m in MODELS}, rep(seg_bt["abc"]), "abc", N_FOLDS)
    by_h = M.by_horizon(y_all, {m: P[m] for m in MODELS})

    # ------------------------------------------------------------------ uncertainty
    cal_pred = np.concatenate([f["LightGBM"] for f in folds[:-1]])
    cal_y = np.concatenate([f["y"] for f in folds[:-1]])
    conf_bt = MondrianConformal().fit(cal_pred, cal_y)
    cover, width = conf_bt.coverage(folds[-1]["LightGBM"], folds[-1]["y"])
    lt_bt = LeadTimeQuantiles().fit(cal_pred, cal_y)
    lt_check = {}
    for lvl in SERVICE_LEVELS:
        q = lt_bt.cum_quantile(folds[-1]["LightGBM"], lvl)
        lt_check[str(lvl)] = float((np.cumsum(folds[-1]["y"], 1) <= q + 1e-6).mean())
    from .conformal import LT_BINS
    cp_last = np.cumsum(folds[-1]["LightGBM"], 1)
    q95 = lt_bt.cum_quantile(folds[-1]["LightGBM"], 0.95)
    ok95 = np.cumsum(folds[-1]["y"], 1) <= q95 + 1e-6
    lt_bins = {f"{LT_BINS[i]:.0f}-{min(LT_BINS[i + 1], 9999):.0f}": float(ok95[(cp_last >= LT_BINS[i]) & (cp_last < LT_BINS[i + 1])].mean())
               for i in range(len(LT_BINS) - 1)}
    log(f"95% lead-time quantile achieved by expected-demand bin: {lt_bins}")
    log(f"conformal 80% band: holdout coverage {cover:.1%}, mean width {width:.2f} units/day")
    log("lead-time quantile calibration (nominal -> achieved): "
        + ", ".join(f"{k}->{v:.1%}" for k, v in lt_check.items()))
    lo_f, hi_f = conf_bt.interval(folds[-1]["LightGBM"])
    cov_by_pat = {pat: float(((folds[-1]["y"] >= lo_f) & (folds[-1]["y"] <= hi_f))[(seg_bt["pattern"] == pat).to_numpy()].mean())
                  for pat in seg_bt["pattern"].unique()}

    conf = MondrianConformal().fit(np.concatenate([f["LightGBM"] for f in folds]), y_all)
    lt = LeadTimeQuantiles().fit(np.concatenate([f["LightGBM"] for f in folds]), y_all)
    save_json(conf.to_dict(), ART_DIR / "conformal.json")
    save_json(lt.to_dict(), ART_DIR / "leadtime.json")

    # relative-error bands for aggregated series (network / category)
    bands = {}
    groups = {"Network": np.ones(n, bool)} | {c: (panel.master["category"] == c).to_numpy() for c in CATEGORY_LIST}
    for g, m in groups.items():
        errs = []
        for f in folds:
            a, b = f["y"][m].sum(0), f["LightGBM"][m].sum(0)
            errs.append(a / np.maximum(b, 1e-9) - 1)
        e = np.concatenate(errs)
        bands[g] = [float(np.quantile(e, 0.10)), float(np.quantile(e, 0.90)), float(np.abs(e).mean())]
    save_json(bands, ART_DIR / "aggbands.json")

    # -------------------------------------------------------- final model & live forecast
    log("training final model on all history")
    final = eng.fit(T, rounds)
    final.save_model(str(ART_DIR / "model.txt"))
    preds, contrib = eng.forecast(final, T, explain=True)
    lo, hi = conf.interval(preds)
    arima_live = np.full((n, H), np.nan, dtype=np.float32)
    arima_live[sample] = arima_forecasts(panel, T, H, sample)
    sn_live = seasonal_naive(panel.S, T, H)

    price = panel.reg[:, T:T + H] * (1 - panel.disc[:, T:T + H])
    cost = panel.master["unit_cost"].to_numpy()[:, None]
    fdates = panel.future_dates
    rep_sku = np.repeat(np.arange(n), H)
    fc = pd.DataFrame({
        "sku_id": rep_sku, "date": np.tile(fdates.values, n), "h": np.tile(np.arange(1, H + 1), n),
        "yhat": preds.reshape(-1), "p10": lo.reshape(-1), "p90": hi.reshape(-1),
        "snaive": sn_live.reshape(-1), "arima": arima_live.reshape(-1),
        "price": price.reshape(-1), "discount": panel.disc[:, T:T + H].reshape(-1),
        "revenue": (preds * price).reshape(-1), "profit": (preds * (price - cost)).reshape(-1),
    })
    fc.to_parquet(ART_DIR / "forecast.parquet", index=False)
    dr = pd.DataFrame({"sku_id": rep_sku, "date": np.tile(fdates.values, n)})
    from .features import GROUP_NAMES
    for gi, g in enumerate(GROUP_NAMES):
        dr[g] = contrib[:, :, gi].reshape(-1)
    dr.to_parquet(ART_DIR / "drivers.parquet", index=False)

    # last-fold view for the product explorer (bands calibrated without that fold)
    f3 = folds[-1]
    bt = pd.DataFrame({
        "sku_id": np.repeat(np.arange(n), H),
        "date": np.tile(panel.dates[f3["t0"]:f3["t0"] + H].values, n),
        "h": np.tile(np.arange(1, H + 1), n), "actual": f3["y"].reshape(-1),
        "lightgbm": f3["LightGBM"].reshape(-1), "p10": lo_f.reshape(-1), "p90": hi_f.reshape(-1),
        "snaive": f3["Seasonal naive"].reshape(-1), "wavg": f3["Weekday avg (4w)"].reshape(-1),
        "arima": f3["ARIMA"].reshape(-1),
    })
    bt.to_parquet(ART_DIR / "backtest_last_fold.parquet", index=False)

    # ------------------------------------------------------------------ SKU table
    seg_now = demand_segments(panel.S, T, panel.master["list_price"].to_numpy())
    hist_price = panel.reg[:, T - 28:T] * (1 - panel.disc[:, T - 28:T])
    sku = pd.concat([panel.master.drop(columns=["true_elasticity"]), seg_now], axis=1)
    sku["last28_units"] = panel.S[:, T - 28:T].sum(1)
    sku["prev28_units"] = panel.S[:, T - 56:T - 28].sum(1)
    sku["last28_revenue"] = (panel.S[:, T - 28:T] * hist_price).sum(1)
    sku["fc28_units"] = preds.sum(1)
    sku["fc28_revenue"] = fc.groupby("sku_id")["revenue"].sum().to_numpy()
    sku["fc28_profit"] = fc.groupby("sku_id")["profit"].sum().to_numpy()
    sku["fc_change_pct"] = (sku["fc28_units"] + 1) / (sku["last28_units"] + 1) - 1
    sku["in_arima_sample"] = False
    sku.loc[sample, "in_arima_sample"] = True
    sku.to_parquet(ART_DIR / "sku_table.parquet", index=False)

    # ------------------------------------------- does the model learn price elasticity?
    log("elasticity audit")
    rng = np.random.default_rng(SEED)
    cand = np.where(panel.S[:, -56:].mean(1) >= 2)[0]
    aud = np.sort(rng.choice(cand, size=min(500 if not fast else 80, len(cand)), replace=False))
    base = eng.forecast(final, T, sel=aud, scenario=Scenario(discount=0.0)).sum(1)
    promo = eng.forecast(final, T, sel=aud, scenario=Scenario(discount=0.20)).sum(1)
    implied = np.log(promo / base) / np.log(0.8)
    el = pd.DataFrame({"sku_id": aud, "category": panel.master["category"].to_numpy()[aud],
                       "true_elasticity": panel.master["true_elasticity"].to_numpy()[aud],
                       "implied_response": implied, "uplift_pct": promo / base - 1})
    el.to_parquet(ART_DIR / "elasticity_audit.parquet", index=False)
    rho = float(spearmanr(el.true_elasticity, el.implied_response)[0])
    log(f"  Spearman(true elasticity, model-implied promo response) = {rho:.2f}")

    # ------------------------------------------------------ importance, history, metrics
    imp = pd.DataFrame({"feature": FEATURES, "gain": final.feature_importance("gain"),
                        "group": GROUP_INDEX}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp.to_csv(ART_DIR / "importance.csv", index=False)

    hist_price_all = panel.reg[:, :T] * (1 - panel.disc[:, :T])
    cat_codes = panel.cat_code
    rows = []
    for ci, c in enumerate(CATEGORY_LIST):
        m = cat_codes == ci
        rows.append(pd.DataFrame({"date": panel.dates, "category": c,
                                  "units": panel.S[m].sum(0),
                                  "revenue": (panel.S[m] * hist_price_all[m]).sum(0)}))
    pd.concat(rows).to_parquet(ART_DIR / "history_by_category.parquet", index=False)

    fold_df.to_csv(ART_DIR / "metrics_by_fold.csv", index=False)
    pooled.to_csv(ART_DIR / "metrics_pooled.csv", index=False)
    arima_cmp.to_csv(ART_DIR / "metrics_arima_subset.csv", index=False)
    by_cat.to_csv(ART_DIR / "metrics_by_category.csv", index=False)
    by_pat.to_csv(ART_DIR / "metrics_by_pattern.csv", index=False)
    by_abc.to_csv(ART_DIR / "metrics_by_abc.csv", index=False)
    by_h.to_csv(ART_DIR / "metrics_by_horizon.csv", index=False)

    lg = pooled.set_index("model")
    summary = {
        "generated": pd.Timestamp.now().isoformat(timespec="seconds"),
        "n_skus": int(n), "history_days": int(T), "horizon": H, "folds": N_FOLDS, "rounds": rounds,
        "last_obs": str(panel.dates[-1].date()), "forecast_start": str(fdates[0].date()),
        "forecast_end": str(fdates[-1].date()),
        "mae_lightgbm": float(lg.loc["LightGBM", "MAE"]),
        "mae_seasonal_naive": float(lg.loc["Seasonal naive", "MAE"]),
        "mae_weekday_avg": float(lg.loc["Weekday avg (4w)", "MAE"]),
        "mae_moving_avg": float(lg.loc["Moving avg (28d)", "MAE"]),
        "lift_vs_seasonal_naive": float(lg.loc["LightGBM", "MAE vs seasonal naive"]),
        "lift_vs_weekday_avg": float(1 - lg.loc["LightGBM", "MAE"] / lg.loc["Weekday avg (4w)", "MAE"]),
        "wape_lightgbm": float(lg.loc["LightGBM", "WAPE"]), "bias_lightgbm": float(lg.loc["LightGBM", "Bias"]),
        "interval_coverage_holdout": cover, "interval_width_holdout": width,
        "interval_nominal": 0.8, "coverage_by_pattern": cov_by_pat,
        "leadtime_calibration": lt_check, "leadtime_calibration_95_by_volume": lt_bins, "elasticity_spearman": rho,
        "arima_sample": int(len(sample)),
        "arima_subset": {r.model: float(r.MAE) for r in arima_cmp.itertuples()},
        "lgbm_vs_arima_subset": float(1 - arima_cmp.set_index("model").loc["LightGBM", "MAE"]
                                      / arima_cmp.set_index("model").loc["ARIMA", "MAE"]),
        "fast_mode": fast,
    }
    with open(ART_DIR / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    log("done. headline: LightGBM MAE {:.3f} vs seasonal naive {:.3f} -> {:.1%} lower".format(
        summary["mae_lightgbm"], summary["mae_seasonal_naive"], summary["lift_vs_seasonal_naive"]))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(fast=ap.parse_args().fast)
