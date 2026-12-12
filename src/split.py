"""Pre/post split, donor pool, and baseline trajectories (the hand-off to Week 2)."""
import json
import numpy as np
import pandas as pd

from . import config as C


def split_periods(df: pd.DataFrame):
    pre = df[df.day_index < C.TREAT_DAY].copy()
    post = df[df.day_index >= C.TREAT_DAY].copy()
    n_fit = int(C.TREAT_DAY * C.FIT_FRACTION)
    pre["window"] = np.where(pre.day_index < n_fit, "fit", "holdout")
    post["window"] = "post"
    return pre, post, n_fit


def donor_pool(df: pd.DataFrame, pre: pd.DataFrame):
    wide = pre.pivot(index="day_index", columns="market_id", values=C.OUTCOME_COL)
    corr = wide.corrwith(wide[C.TREATED_MARKET]).drop(C.TREATED_MARKET)
    meta = df.groupby("market_id")[["is_neighbor"]].first()
    ok = [m for m in corr.index
          if meta.loc[m, "is_neighbor"] == 0 and corr[m] >= C.MIN_PRE_CORR]
    excluded = {m: ("spillover neighbour" if meta.loc[m, "is_neighbor"] else "low pre-period correlation")
                for m in corr.index if m not in ok}
    return sorted(ok), excluded, corr


def baseline(df, donors, n_fit):
    """Naive benchmark Week 2 must beat: scaled mean of the donor pool."""
    wide = df.pivot(index="day_index", columns="market_id", values=C.OUTCOME_COL)
    y = wide[C.TREATED_MARKET]
    naive = wide[donors].mean(axis=1)
    scale = y.iloc[:n_fit].mean() / naive.iloc[:n_fit].mean()
    naive = naive * scale
    fit = slice(0, n_fit)
    hold = slice(n_fit, C.TREAT_DAY)
    mspe = lambda a, b: float(np.mean((a - b) ** 2))
    return naive, {
        "naive_mean_donor_mspe_fit": round(mspe(y.iloc[fit], naive.iloc[fit]), 2),
        "naive_mean_donor_mspe_holdout": round(mspe(y.iloc[hold], naive.iloc[hold]), 2),
        "naive_mean_donor_rmspe_holdout_pct_of_mean_revenue":
            round(100 * np.sqrt(mspe(y.iloc[hold], naive.iloc[hold])) / y.iloc[hold].mean(), 2),
    }


def run_split(df: pd.DataFrame):
    pre, post, n_fit = split_periods(df)
    donors, excluded, corr = donor_pool(df, pre)
    naive, bench = baseline(df, donors, n_fit)

    # naive pre/post - shows the bias a careless analyst would report
    t = df[df.market_id == C.TREATED_MARKET]
    naive_prepost = (t[t.day_index >= C.TREAT_DAY].revenue.mean() /
                     t[t.day_index < C.TREAT_DAY].revenue.mean() - 1) * 100

    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    pre.to_csv(C.PROC_DIR / "pre_period.csv", index=False)
    post.to_csv(C.PROC_DIR / "post_period.csv", index=False)
    wide = df.pivot(index="date", columns="market_id", values=C.OUTCOME_COL)
    wide.to_csv(C.PROC_DIR / "revenue_wide.csv")

    info = {
        "treated_market": C.TREATED_MARKET,
        "treatment_start_day_index": C.TREAT_DAY,
        "treatment_start_date": str(df[df.day_index == C.TREAT_DAY].date.iloc[0].date()),
        "pre_days": C.TREAT_DAY, "fit_days": n_fit, "holdout_days": C.TREAT_DAY - n_fit,
        "post_days": int(df.day_index.max() + 1 - C.TREAT_DAY),
        "donor_pool": donors, "donor_pool_size": len(donors),
        "excluded_from_donors": excluded,
        "pre_corr_with_treated": {k: round(float(v), 3) for k, v in corr.items()},
        "benchmarks_to_beat": bench,
        "naive_pre_post_lift_pct_BIASED": round(float(naive_prepost), 2),
    }
    (C.PROC_DIR / "split_info.json").write_text(json.dumps(info, indent=2))
    return info, naive
