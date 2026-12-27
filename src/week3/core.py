"""Estimation engine used by Week 3: synthetic control + two-way-FE Double ML.

Both estimators live here (small and tested) so Week 3 runs on its own and the
sensitivity tests can refit them many times.
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config as C

T0 = C.TREAT_DAY


# ------------------------------------------------------------------ data
def load():
    df = pd.read_csv(C.PROC_DIR / "panel.csv", parse_dates=["date"])
    info = json.loads((C.PROC_DIR / "split_info.json").read_text())
    return df, info


def wides(df):
    w = {
        "rev": df.pivot(index="day_index", columns="market_id", values="revenue"),
        "lcomp": np.log(df.pivot(index="day_index", columns="market_id", values="competitor_price")),
        "lmkt": np.log(df.pivot(index="day_index", columns="market_id", values="marketing_spend")),
    }
    w["weekend"] = df[df.market_id == C.TREATED_MARKET].set_index("day_index").is_weekend
    return w


def truth():
    gt = json.loads((C.RAW_DIR / "ground_truth.json").read_text())
    daily = pd.read_csv(C.RAW_DIR / "ground_truth_daily.csv")
    return gt, daily


# ------------------------------------------------------------------ synthetic control
def solve_weights(x1, X0):
    """min ||x1 - X0 w||^2  s.t.  w >= 0, sum(w) = 1."""
    J = X0.shape[1]
    res = minimize(
        lambda w: np.sum((x1 - X0 @ w) ** 2), np.full(J, 1 / J),
        jac=lambda w: -2 * X0.T @ (x1 - X0 @ w), method="SLSQP", bounds=[(0, 1)] * J,
        constraints=({"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(J)},),
        options={"maxiter": 500, "ftol": 1e-12})
    wts = np.clip(res.x, 0, None)
    return wts / wts.sum()


def fe_betas(w, markets):
    """Elasticity of log revenue to log competitor price / marketing (two-way FE, untreated markets)."""
    def dm(M):
        return M.sub(M.mean(axis=0), axis=1).sub(M.mean(axis=1), axis=0) + M.values.mean()
    y = dm(np.log(w["rev"][markets])).values.ravel()
    X = np.column_stack([dm(w[k][markets]).values.ravel() for k in ("lcomp", "lmkt")])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"lcomp": float(b[0]), "lmkt": float(b[1])}


@dataclass
class SC:
    weights: pd.Series
    actual: pd.Series
    raw: pd.Series       # plain synthetic control
    adj: pd.Series       # covariate-adjusted synthetic control
    fit_end: int


def run_sc(w, target, donors, fit_end, betas):
    R = w["rev"]
    y, D = R[target], R[donors]
    m_y, m_d = y.iloc[:fit_end].mean(), D.iloc[:fit_end].mean()
    wts = solve_weights((y / m_y).iloc[:fit_end].values, (D / m_d).iloc[:fit_end].values)
    raw = pd.Series((D / m_d).values @ wts * m_y, index=y.index)
    adj_log = np.zeros(len(y))
    for k, b in betas.items():
        diff = w[k][target].values - w[k][donors].values @ wts
        adj_log += b * (diff - diff[:fit_end].mean())
    return SC(pd.Series(wts, index=donors), y, raw, raw * np.exp(adj_log), fit_end)


def gap_stats(sc, start, end=None, which="adj"):
    a, c = sc.actual.iloc[start:end], getattr(sc, which).iloc[start:end]
    return {"att_abs": float((a - c).mean()), "att_pct": float((a / c - 1).mean() * 100),
            "log_gap": float(np.log(a / c).mean())}


def rmspe(sc, start, end, which="adj"):
    a, c = sc.actual.iloc[start:end], getattr(sc, which).iloc[start:end]
    return float(np.sqrt(np.mean((a - c) ** 2)))


# ------------------------------------------------------------------ double ML
LEARNERS = {
    "hgb": lambda s: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=s),
    "rf": lambda s: RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=s),
    "lasso": lambda s: make_pipeline(StandardScaler(), Lasso(alpha=0.001)),
}


def twfe(M):
    return M.sub(M.mean(axis=0), axis=1).sub(M.mean(axis=1), axis=0) + M.values.mean()


def features(w, markets):
    lc, lm = w["lcomp"][markets], w["lmkt"][markets]
    f = {
        "lcomp": lc, "lmkt": lm,
        "lcomp_l1": lc.shift(1), "lcomp_l7": lc.shift(7), "lmkt_l1": lm.shift(1),
        "lcomp_r7": lc.rolling(7, min_periods=1).mean(), "lmkt_r7": lm.rolling(7, min_periods=1).mean(),
        "lcomp_sq": (lc - lc.mean()) ** 2, "lc_x_lm": lc * lm,
    }
    return {k: v.bfill() for k, v in f.items()}


def treat_frame(w, markets, treated=C.TREATED_MARKET, start=T0, mask=None):
    D = pd.DataFrame(0.0, index=w["rev"].index, columns=markets)
    D.loc[D.index >= start, treated] = 1.0
    if mask is not None:
        D = D.mul(mask.reindex(D.index).astype(float), axis=0)
    return D


def _flat(M):
    return M.values.ravel()


def dml(w, markets, treatments, learner="hgb", n_folds=5, seed=0, drop_groups=(), noise=False,
        keep_resid=False):
    """Partially-linear DML, two-way fixed effects, cross-fitting. Effects are in log points.

    treatments: {name: wide 0/1 DataFrame (day x market)}.
    SE is clustered by market (only one treated cluster -> treat as indicative; use placebo inference).
    """
    feats = features(w, markets)
    if drop_groups:
        feats = {k: v for k, v in feats.items()
                 if not any(k.startswith(g) or (g in ("lcomp", "lmkt") and k == "lc_x_lm") for g in drop_groups)}
    if not feats:   # no covariates left: constant column == no adjustment
        feats = {"const": pd.DataFrame(0.0, index=w["rev"].index, columns=markets)}
    if noise:
        rng = np.random.default_rng(seed + 999)
        feats["noise"] = pd.DataFrame(rng.normal(size=feats["lcomp"].shape),
                                      index=feats["lcomp"].index, columns=markets)
    X = np.column_stack([_flat(twfe(v)) for v in feats.values()])
    Y = _flat(twfe(np.log(w["rev"][markets])))
    Ds = {k: _flat(twfe(v)) for k, v in treatments.items()}
    cluster = np.tile(np.arange(len(markets)), len(w["rev"]))   # row-major: day x market

    rY = np.zeros_like(Y)
    rD = {k: np.zeros_like(Y) for k in Ds}
    r2 = {"y": [], **{k: [] for k in Ds}}
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(X):
        m = LEARNERS[learner](seed).fit(X[tr], Y[tr])
        rY[te] = Y[te] - m.predict(X[te])
        r2["y"].append(1 - np.sum(rY[te] ** 2) / np.sum((Y[te] - Y[tr].mean()) ** 2))
        for k, d in Ds.items():
            m = LEARNERS[learner](seed).fit(X[tr], d[tr])
            rD[k][te] = d[te] - m.predict(X[te])
            r2[k].append(1 - np.sum(rD[k][te] ** 2) / np.sum((d[te] - d[tr].mean()) ** 2))

    names = list(Ds)
    R = np.column_stack([rD[k] for k in names])
    theta = np.linalg.solve(R.T @ R, R.T @ rY)
    e = rY - R @ theta
    bread = np.linalg.inv(R.T @ R)
    meat = sum(np.outer(R[cluster == g].T @ e[cluster == g], R[cluster == g].T @ e[cluster == g])
               for g in np.unique(cluster))
    se = np.sqrt(np.diag(bread @ meat @ bread))
    out = {"theta": dict(zip(names, theta.astype(float))), "se": dict(zip(names, se.astype(float))),
           "oof_r2": {k: float(np.mean(v)) for k, v in r2.items()}, "n": int(len(Y))}
    if keep_resid:
        out.update(rY=rY, rD=rD, X=X, Y=Y, D=Ds, feature_names=list(feats))
    return out


def pct(log_points):
    return float(np.expm1(log_points) * 100)
