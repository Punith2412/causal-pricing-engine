import json
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.week3 import core as K
from src.week3 import effects as EF
from src.week3 import sensitivity as SE


@pytest.fixture(scope="module")
def ctx():
    from src.data_generator import write_raw
    from src.ingest import ingest
    from src.split import run_split
    write_raw()
    df, _ = ingest()
    run_split(df)
    df, info = K.load()
    w = K.wides(df)
    donors = info["donor_pool"]
    return w, donors, K.fe_betas(w, donors)


def test_solve_weights_simplex():
    rng = np.random.default_rng(0)
    X0 = rng.normal(1, 0.2, (50, 6))
    true_w = np.array([.5, .3, .2, 0, 0, 0])
    w = K.solve_weights(X0 @ true_w, X0)
    assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all()
    assert np.abs(w - true_w).max() < 0.02          # recovers exact convex combination


def test_elasticities_recovered(ctx):
    _, _, betas = ctx
    assert abs(betas["lcomp"] - 1.2) < 0.1          # generator uses 1.2
    assert abs(betas["lmkt"] - 0.35) < 0.1          # generator uses 0.35


def test_sc_pre_fit_and_positive_effect(ctx):
    w, donors, betas = ctx
    sc = K.run_sc(w, C.TREATED_MARKET, donors, K.T0, betas)
    assert abs(sc.weights.sum() - 1) < 1e-9
    pre_gap = np.log(sc.actual / sc.adj).iloc[:K.T0].abs().mean()
    assert pre_gap < 0.06
    assert K.gap_stats(sc, K.T0)["att_pct"] > 3


def test_adjustment_removes_competitor_confounding(ctx):
    w, donors, betas = ctx
    sc = K.run_sc(w, C.TREATED_MARKET, donors, K.T0, betas)
    truth = json.loads((C.RAW_DIR / "ground_truth.json").read_text())["true_att_pct"]
    raw_err = abs(K.gap_stats(sc, K.T0, which="raw")["att_pct"] - truth)
    adj_err = abs(K.gap_stats(sc, K.T0)["att_pct"] - truth)
    assert adj_err < raw_err


def test_dml_estimates_and_learner_agreement(ctx):
    w, donors, _ = ctx
    mk = [C.TREATED_MARKET] + donors
    D = {"ate": K.treat_frame(w, mk)}
    est = [K.pct(K.dml(w, mk, D, learner=l)["theta"]["ate"]) for l in ("hgb", "lasso")]
    assert max(est) - min(est) < 1.0
    assert all(3 < e < 16 for e in est)


def test_dml_placebo_treatment_near_zero(ctx):
    w, donors, _ = ctx
    est = K.dml(w, donors, {"ate": K.treat_frame(w, donors, treated=donors[3])})
    assert abs(K.pct(est["theta"]["ate"])) < 5


def test_cate_partitions_are_exhaustive_over_post(ctx):
    w, _, _ = ctx
    for part in EF.day_groups(w).values():
        total = sum(m.astype(int) for m in part.values())
        post = (w["rev"].index >= K.T0)
        assert (total.values == post.astype(int)).all()


def test_full_effect_cates_match_truth_within_noise(ctx):
    w, donors, betas = ctx
    _, daily = K.truth()
    sc = K.run_sc(w, C.TREATED_MARKET, donors, K.T0, betas)
    g = EF.day_groups(w)["partition_cells"]
    for cell in ("full_weekday", "full_weekend"):
        err = EF.sc_group_pct(sc, g[cell]) - EF.truth_pct(daily, g[cell])
        assert abs(err) < 6                          # ~2 sd of the simulation noise


def test_placebo_space_inference(ctx):
    w, donors, betas = ctx
    res, tab, _ = SE.placebo_space(w, donors, betas)
    assert tab.shape[0] == len(donors) + 1
    assert 0 < res["p_value_two_sided_att"] <= 0.10


def test_placebo_time_small(ctx):
    w, donors, betas = ctx
    t = SE.placebo_time(w, donors, betas)
    assert t.effect_pct_adj.abs().max() < 5


def test_unobserved_confounding_robustness_value(ctx):
    w, donors, _ = ctx
    mk = [C.TREATED_MARKET] + donors
    base = K.dml(w, mk, {"ate": K.treat_frame(w, mk)}, keep_resid=True)
    ob = SE.omitted_variable_bias(base, base["feature_names"])
    assert 0 < ob["robustness_value"] < 1
    for b in ob["benchmarks"].values():
        assert b["adjusted_pct"]["1x_as_strong"] <= ob["theta_pct"] + 1e-6
