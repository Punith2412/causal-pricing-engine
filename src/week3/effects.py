"""ATE and CATE: synthetic-control and DML estimates, validated against the known truth."""
import numpy as np
import pandas as pd

from .. import config as C
from . import core as K


def day_groups(w):
    idx = w["rev"].index
    post = pd.Series(idx >= K.T0, index=idx)
    we = w["weekend"].reindex(idx) == 1
    ramp = post & pd.Series((idx - K.T0) < C.RAMP_DAYS, index=idx)
    full = post & ~ramp
    return {
        "partition_all": {"all_post": post},
        "partition_weekend": {"weekday": post & ~we, "weekend": post & we},
        "partition_phase": {"ramp_phase": ramp, "full_phase": full},
        "partition_cells": {"ramp_weekday": ramp & ~we, "ramp_weekend": ramp & we,
                            "full_weekday": full & ~we, "full_weekend": full & we},
    }


def truth_pct(daily, mask, market=C.TREATED_MARKET):
    t = daily[daily.market_id == market].set_index("day_index")
    m = mask.reindex(t.index).fillna(False).astype(bool)
    return float((t.revenue[m] / t.revenue_counterfactual[m] - 1).mean() * 100)


def sc_group_pct(sc, mask, which="adj"):
    c = getattr(sc, which)
    m = mask.reindex(sc.actual.index).fillna(False).astype(bool)
    return float((sc.actual[m] / c[m] - 1).mean() * 100)


def estimate_all(w, donors, betas, sc, daily):
    """Return a tidy table: group x method, with the truth alongside (validation only)."""
    mk = [C.TREATED_MARKET] + donors
    rows = []
    for part, groups in day_groups(w).items():
        treatments = {g: K.treat_frame(w, mk, mask=m) for g, m in groups.items()}
        res = K.dml(w, mk, treatments)
        for g, m in groups.items():
            rows.append({
                "partition": part, "group": g, "n_days": int(m.sum()),
                "sc_raw_pct": sc_group_pct(sc, m, "raw"),
                "sc_adj_pct": sc_group_pct(sc, m, "adj"),
                "dml_pct": K.pct(res["theta"][g]),
                "dml_se_logpts": res["se"][g],
                "truth_pct": truth_pct(daily, m),
            })
    tab = pd.DataFrame(rows)
    tab["sc_adj_err"] = tab.sc_adj_pct - tab.truth_pct
    tab["dml_err"] = tab.dml_pct - tab.truth_pct
    return tab


def spillover(w, donors, betas, daily):
    """Treat each same-region neighbour as pseudo-treated: estimate its revenue change and the net system effect."""
    out = {}
    for n in C.NEIGHBOR_MARKETS:
        sc = K.run_sc(w, n, donors, K.T0, betas)
        g = K.gap_stats(sc, K.T0)
        t = daily[(daily.market_id == n) & (daily.day_index >= K.T0)]
        out[n] = {"att_pct": g["att_pct"], "att_abs": g["att_abs"],
                  "truth_pct": float((t.revenue / t.revenue_counterfactual - 1).mean() * 100),
                  "truth_abs": float((t.revenue - t.revenue_counterfactual).mean())}
    return out
