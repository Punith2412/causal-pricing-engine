import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .. import config as C
from . import core as K

OUT = C.REPORT_DIR / "week3" / "figures"
RED, BLUE, GREY, GREEN, ORANGE = "#d62728", "#1f77b4", "#b8b8b8", "#2ca02c", "#ff7f0e"


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def forest(rows, truth, name="estimates_forest.png"):
    """rows: list of (label, point, low, high)."""
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 1.5))
    for i, (lab, p, lo, hi) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color=BLUE, lw=2)
        ax.plot(p, i, "o", color=BLUE)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
    ax.axvline(truth, color=RED, ls="--", label=f"True effect ({truth:.2f}%)")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Revenue lift (%)"); ax.set_title("Causal lift estimates and robustness checks"); ax.legend()
    _save(fig, name)


def placebo_space(paths, treated_pct_path, name="placebo_in_space.png"):
    fig, ax = plt.subplots(figsize=(11, 5))
    for u, s in paths.items():
        if u != C.TREATED_MARKET:
            ax.plot(s.index, s.values, color=GREY, lw=0.8)
    s = paths[C.TREATED_MARKET]
    ax.plot(s.index, s.values, color=RED, lw=2.2, label=f"Treated ({C.TREATED_MARKET})")
    ax.axvline(K.T0, color="k", ls=":"); ax.axhline(0, color="k", lw=0.5)
    ax.set_title("Placebo-in-space: gap (actual vs synthetic, %) - treated (red) vs each donor as pseudo-treated (grey)")
    ax.set_xlabel("Day index"); ax.set_ylabel("Gap (%)"); ax.legend()
    _save(fig, name)


def placebo_time(tab, real_att, name="placebo_in_time.png"):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(tab.fake_launch_day.astype(str), tab.effect_pct_adj, color=BLUE, label="Fake-launch 'effect' (adjusted SC)")
    ax.axhline(0, color="k", lw=0.8); ax.axhline(real_att, color=RED, ls="--", label=f"Real estimate ({real_att:.1f}%)")
    ax.set_xlabel("Fake launch day"); ax.set_ylabel("Estimated lift (%)")
    ax.set_title("Placebo-in-time: effects before the real launch should be ~0"); ax.legend()
    _save(fig, name)


def cate(tab, name="cate_validation.png"):
    t = tab[tab.partition.isin(["partition_weekend", "partition_cells"])]
    x = np.arange(len(t)); wd = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - wd, t.sc_adj_pct, wd, label="Synthetic control (adjusted)", color=BLUE)
    ax.bar(x, t.dml_pct, wd, label="Double ML", color=ORANGE)
    ax.bar(x + wd, t.truth_pct, wd, label="Truth (validation)", color=GREEN)
    ax.set_xticks(x); ax.set_xticklabels(t.group, rotation=20)
    ax.set_ylabel("Revenue lift (%)"); ax.set_title("Conditional effects (CATE): weekday vs weekend, ramp vs full effect"); ax.legend()
    _save(fig, name)


def sensitivity_contour(ob, name="unobserved_confounding.png"):
    ratio, theta = ob["_ratio"], ob["_theta"]
    g = np.linspace(0.0, 0.5, 120)
    A, B = np.meshgrid(g, g)
    Z = np.expm1(theta - np.sqrt(A * B / (1 - B)) * ratio) * 100
    fig, ax = plt.subplots(figsize=(7.5, 6))
    cs = ax.contourf(A, B, Z, levels=np.linspace(min(Z.min(), -1), max(Z.max(), 1), 14), cmap="RdYlGn")
    ax.contour(A, B, Z, levels=[0], colors="k", linewidths=2)
    fig.colorbar(cs, label="Adjusted lift (%)")
    ax.set_xlabel("Confounder's share of residual outcome variance (R²_yz)")
    ax.set_ylabel("Confounder's share of residual treatment variance (R²_dz)")
    ax.set_title("Unobserved-confounder sensitivity (black line = effect explained away)")
    _save(fig, name)


def rolling(tab, name="rolling_origin_cv.png"):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(tab.origin_day, tab.bias_pct_raw, "o-", color=GREY, label="Raw SC bias")
    ax.plot(tab.origin_day, tab.bias_pct_adj, "o-", color=BLUE, label="Adjusted SC bias")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Forecast origin (day)"); ax.set_ylabel("Forecast bias, next 10 days (%)")
    ax.set_title("Rolling-origin CV: out-of-sample counterfactual bias (true effect = 0)"); ax.legend()
    _save(fig, name)


def monte_carlo(tab, name="monte_carlo_errors.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [tab.sc_raw_pct - tab.truth_pct, tab.sc_adj_pct - tab.truth_pct, tab.dml_pct - tab.truth_pct]
    ax.boxplot(data, showmeans=True)
    ax.set_xticklabels(["SC raw", "SC adjusted", "DML"])
    ax.axhline(0, color=RED, ls="--"); ax.set_ylabel("Error vs true lift (pp)")
    ax.set_title(f"Estimator error across {len(tab)} simulated marketplaces")
    _save(fig, name)
