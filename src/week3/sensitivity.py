"""Robustness of the causal estimate to violations of its assumptions."""
import numpy as np
import pandas as pd

from .. import config as C
from . import core as K

TR = C.TREATED_MARKET


def _log_gap(sc):
    return np.log(sc.actual / sc.adj)


# ---------------------------------------------------- 1. placebo-in-space (permutation inference)
def placebo_space(w, donors, betas):
    """Pretend each donor was treated; compare the treated market's post/pre fit ratio to that distribution."""
    rows, paths = [], {}
    for unit in [TR] + donors:
        pool = [d for d in donors if d != unit]
        sc = K.run_sc(w, unit, pool, K.T0, betas)
        lg = _log_gap(sc)
        pre, post = np.sqrt(np.mean(lg.iloc[:K.T0] ** 2)), np.sqrt(np.mean(lg.iloc[K.T0:] ** 2))
        rows.append({"unit": unit, "pre_rmspe": pre, "post_rmspe": post, "ratio": post / pre,
                     "att_pct": K.gap_stats(sc, K.T0)["att_pct"], "mean_log_gap": float(lg.iloc[K.T0:].mean())})
        paths[unit] = (sc.actual / sc.adj - 1) * 100
    tab = pd.DataFrame(rows).set_index("unit")
    t, pl = tab.loc[TR], tab.drop(TR)
    keep = pl[pl.pre_rmspe <= 2 * t.pre_rmspe]
    res = {
        "n_placebos": len(pl),
        "p_value_ratio": float((1 + (pl.ratio >= t.ratio).sum()) / (len(pl) + 1)),
        "p_value_ratio_good_fit_only": float((1 + (keep.ratio >= t.ratio).sum()) / (len(keep) + 1)),
        "p_value_two_sided_att": float((1 + (pl.mean_log_gap.abs() >= abs(t.mean_log_gap)).sum()) / (len(pl) + 1)),
        "n_placebos_good_fit": len(keep),
        "treated_ratio": float(t.ratio),
        "placebo_att_pct_mean": float(pl.att_pct.mean()),
        "placebo_att_pct_sd": float(pl.att_pct.std()),
        "treated_att_pct": float(t.att_pct),
        "placebo_band_95_pct": [float(t.att_pct - 1.96 * pl.att_pct.std()), float(t.att_pct + 1.96 * pl.att_pct.std())],
    }
    return res, tab, paths


# ---------------------------------------------------- 2. placebo-in-time
def placebo_time(w, donors, betas, fake_dates=(60, 75, 90, 100)):
    """Fit on days before a fake launch, measure the 'effect' between the fake launch and the real one. Truth = 0."""
    rows = []
    for f in fake_dates:
        sc = K.run_sc(w, TR, donors, f, betas)
        rows.append({"fake_launch_day": f, "horizon_days": K.T0 - f,
                     "effect_pct_adj": K.gap_stats(sc, f, K.T0)["att_pct"],
                     "effect_pct_raw": K.gap_stats(sc, f, K.T0, "raw")["att_pct"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------- 3. leave-one-donor-out
def leave_one_out(w, donors, betas, sc, top=5):
    rows = []
    for d in sc.weights.sort_values(ascending=False).index[:top]:
        s = K.run_sc(w, TR, [x for x in donors if x != d], K.T0, betas)
        rows.append({"dropped_donor": d, "dropped_weight": float(sc.weights[d]),
                     "att_pct": K.gap_stats(s, K.T0)["att_pct"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------- 4. DML refutation tests
def dml_refuters(w, donors, base, seed=0):
    mk = [TR] + donors
    D = {"ate": K.treat_frame(w, mk)}
    out = {"baseline_pct": K.pct(base["theta"]["ate"])}

    # (a) random common cause: add a pure-noise covariate -> estimate must not move
    r = K.dml(w, mk, D, noise=True, seed=seed)
    out["random_common_cause_pct"] = K.pct(r["theta"]["ate"])

    # (b) data subset: random 80% of donors -> estimate must be stable
    rng = np.random.default_rng(seed)
    sub = []
    for i in range(10):
        keep = list(rng.choice(donors, int(0.8 * len(donors)), replace=False))
        m2 = [TR] + keep
        sub.append(K.pct(K.dml(w, m2, {"ate": K.treat_frame(w, m2)}, seed=i)["theta"]["ate"]))
    out["subset_pct"] = {"mean": float(np.mean(sub)), "min": float(np.min(sub)), "max": float(np.max(sub))}

    # (c) placebo treatment: give the treatment to a random untreated donor -> estimate must be ~0
    plc = []
    for j in rng.choice(donors, 10, replace=False):
        plc.append(K.pct(K.dml(w, donors, {"ate": K.treat_frame(w, donors, treated=j)}, seed=0)["theta"]["ate"]))
    out["placebo_treatment_pct"] = {"mean": float(np.mean(plc)), "sd": float(np.std(plc)),
                                    "min": float(np.min(plc)), "max": float(np.max(plc))}

    # (d) drop observed confounders -> shows how much each one matters
    out["omit_competitor_price_pct"] = K.pct(K.dml(w, mk, D, drop_groups=("lcomp",))["theta"]["ate"])
    out["omit_marketing_pct"] = K.pct(K.dml(w, mk, D, drop_groups=("lmkt",))["theta"]["ate"])
    out["omit_both_pct"] = K.pct(K.dml(w, mk, D, drop_groups=("lcomp", "lmkt"))["theta"]["ate"])
    return out


# ---------------------------------------------------- 5. unobserved confounding (Cinelli & Hazlett 2020)
def _partial_r2(y, z, controls):
    def ssr(X):
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return np.sum((y - X @ b) ** 2)
    return 1 - ssr(np.column_stack([controls, z])) / ssr(controls)


def omitted_variable_bias(res, feature_names):
    """How strong must an unobserved confounder be to explain away the estimate?

    Works on the DML residuals. R2_dz = share of residual treatment variance the confounder explains;
    R2_yz = share of residual outcome variance it explains. Strength benchmarks come from observed covariates.
    """
    rY, rD = res["rY"], res["rD"]["ate"]
    theta = float(rD @ rY / (rD @ rD))
    ratio = float(np.std(rY - theta * rD) / np.std(rD))
    f = abs(theta) / ratio
    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    bias = lambda r2yz, r2dz: np.sqrt(r2yz * r2dz / (1 - r2dz)) * ratio
    X, Y, D = res["X"], res["Y"], res["D"]["ate"]
    bench = {}
    for name in ("lcomp", "lmkt"):
        j = feature_names.index(name)
        others = np.delete(X, j, axis=1)
        r2dz = _partial_r2(D, X[:, j], others)
        r2yz = _partial_r2(Y, X[:, j], np.column_stack([others, D]))
        bench[name] = {"R2_dz": float(r2dz), "R2_yz": float(r2yz), "adjusted_pct": {
            f"{k}x_as_strong": K.pct(theta - bias(min(k * r2yz, .99), min(k * r2dz, .99))) for k in (1, 2, 3)}}
    return {"theta_pct": K.pct(theta), "robustness_value": float(rv),
            "interpretation": (f"An unobserved confounder would need to explain {rv:.1%} of the residual variance of "
                               "BOTH treatment and revenue to bring the estimate to zero."),
            "benchmarks": bench, "_ratio": ratio, "_theta": theta}
