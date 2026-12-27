"""Reliability of the causal models: out-of-time CV, nuisance-model CV, and repeated-simulation validation."""
import numpy as np
import pandas as pd

from .. import config as C
from ..data_generator import generate
from . import core as K
from . import effects as EF

TR = C.TREATED_MARKET


# ---------------------------------------------------- 1. rolling-origin CV of the synthetic control
def rolling_origin(w, donors, betas, origins=(50, 60, 70, 80, 90, 100, 110), horizon=10):
    """Fit on days < origin, forecast the next `horizon` days (no treatment present, so true effect = 0)."""
    rows = []
    for o in origins:
        sc = K.run_sc(w, TR, donors, o, betas)
        y = sc.actual.iloc[o:o + horizon]
        naive = w["rev"][donors].mean(axis=1)
        naive = naive * w["rev"][TR].iloc[:o].mean() / naive.iloc[:o].mean()
        rows.append({
            "origin_day": o,
            "bias_pct_adj": K.gap_stats(sc, o, o + horizon)["att_pct"],
            "bias_pct_raw": K.gap_stats(sc, o, o + horizon, "raw")["att_pct"],
            "rmspe_pct_adj": 100 * K.rmspe(sc, o, o + horizon) / y.mean(),
            "rmspe_pct_naive": 100 * float(np.sqrt(np.mean((y - naive.iloc[o:o + horizon]) ** 2))) / y.mean(),
        })
    tab = pd.DataFrame(rows)
    return tab, {
        "mean_abs_bias_pct_adj": float(tab.bias_pct_adj.abs().mean()),
        "mean_abs_bias_pct_raw": float(tab.bias_pct_raw.abs().mean()),
        "mean_rmspe_pct_adj": float(tab.rmspe_pct_adj.mean()),
        "mean_rmspe_pct_naive": float(tab.rmspe_pct_naive.mean()),
    }


def rolling_origin_donors(w, donors, betas, origins=(50, 60, 70, 80, 90, 100, 110), horizon=10):
    """Same CV run on every donor (pseudo-treated, no treatment present): the marketplace's own noise floor."""
    rows = []
    for u in donors:
        pool = [d for d in donors if d != u]
        for o in origins:
            sc = K.run_sc(w, u, pool, o, betas)
            rows.append({"unit": u, "origin_day": o, "bias_pct": K.gap_stats(sc, o, o + horizon)["att_pct"]})
    t = pd.DataFrame(rows)
    per_unit = t.groupby("unit").bias_pct.agg(mean_abs=lambda x: x.abs().mean(), mean_signed="mean")
    return t, {"donor_mean_abs_bias_median": float(per_unit.mean_abs.median()),
               "donor_mean_abs_bias_p90": float(per_unit.mean_abs.quantile(0.9)),
               "donor_mean_signed_bias_mean": float(per_unit.mean_signed.mean())}


# ---------------------------------------------------- 2. DML nuisance-model CV + learner/seed stability
def dml_stability(w, donors, learners=("hgb", "rf", "lasso"), seeds=(0, 1, 2, 3, 4)):
    mk = [TR] + donors
    D = {"ate": K.treat_frame(w, mk)}
    rows = []
    for l in learners:
        for s in seeds:
            r = K.dml(w, mk, D, learner=l, seed=s)
            rows.append({"learner": l, "seed": s, "ate_pct": K.pct(r["theta"]["ate"]),
                         "oof_r2_outcome_model": r["oof_r2"]["y"], "oof_r2_treatment_model": r["oof_r2"]["ate"]})
    tab = pd.DataFrame(rows)
    summ = tab.groupby("learner").agg(ate_pct_mean=("ate_pct", "mean"), ate_pct_sd=("ate_pct", "std"),
                                      r2_outcome=("oof_r2_outcome_model", "mean"),
                                      r2_treatment=("oof_r2_treatment_model", "mean"))
    return tab, summ, {"spread_across_learners_pp": float(summ.ate_pct_mean.max() - summ.ate_pct_mean.min())}


# ---------------------------------------------------- 3. repeated-simulation validation (Monte Carlo)
def _build(seed):
    meta, tx, comp, _, td = generate(seed)
    tx = tx.drop_duplicates(["market_id", "date"])
    comp = comp.sort_values(["market_id", "date"]).copy()
    comp["competitor_price"] = comp.groupby("market_id").competitor_price.transform(
        lambda s: s.ffill(limit=3).bfill(limit=3))
    d = tx.merge(comp, on=["market_id", "date"])
    d["day_index"] = (d.date - d.date.min()).dt.days
    w = {"rev": d.pivot(index="day_index", columns="market_id", values="revenue"),
         "lcomp": np.log(d.pivot(index="day_index", columns="market_id", values="competitor_price")),
         "lmkt": np.log(d.pivot(index="day_index", columns="market_id", values="marketing_spend"))}
    w["weekend"] = td[td.market_id == TR].set_index("day_index").is_weekend
    t = td[(td.market_id == TR) & (td.day_index >= K.T0)]
    return w, float((t.revenue / t.revenue_counterfactual - 1).mean() * 100), td


def monte_carlo(n=20):
    """Re-simulate the marketplace n times and measure each estimator's error against the known effect."""
    rows = []
    for seed in range(1, n + 1):
        w, true_pct, td = _build(seed)
        donors = [m for m in w["rev"].columns if m != TR and m not in C.NEIGHBOR_MARKETS]
        b = K.fe_betas(w, donors)
        sc = K.run_sc(w, TR, donors, K.T0, b)
        mk = [TR] + donors
        r = K.dml(w, mk, {"ate": K.treat_frame(w, mk)})
        grp = {}
        for g, m in {**EF.day_groups(w)["partition_weekend"], **EF.day_groups(w)["partition_cells"],
                     **EF.day_groups(w)["partition_phase"]}.items():
            grp[f"err_{g}"] = EF.sc_group_pct(sc, m) - EF.truth_pct(td, m)
        rows.append({"seed": seed, "truth_pct": true_pct, **grp,
                     "sc_raw_pct": K.gap_stats(sc, K.T0, which="raw")["att_pct"],
                     "sc_adj_pct": K.gap_stats(sc, K.T0)["att_pct"],
                     "dml_pct": K.pct(r["theta"]["ate"])})
    tab = pd.DataFrame(rows)
    summ = {}
    for c in ("sc_raw_pct", "sc_adj_pct", "dml_pct"):
        e = tab[c] - tab.truth_pct
        summ[c] = {"mean_error_pp": float(e.mean()), "sd_pp": float(e.std()),
                   "rmse_pp": float(np.sqrt((e ** 2).mean()))}
    summ["sc_adj_group_errors_pp"] = {
        c[4:]: {"mean_error_pp": float(tab[c].mean()), "sd_pp": float(tab[c].std())}
        for c in tab.columns if c.startswith("err_")}
    return tab, summ
