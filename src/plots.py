"""Baseline trajectory diagnostics."""
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C


def baseline_plots(df: pd.DataFrame, donors, naive):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    wide = df.pivot(index="day_index", columns="market_id", values=C.OUTCOME_COL)
    y = wide[C.TREATED_MARKET]

    # 1. treated vs donors
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for d in donors:
        ax.plot(wide.index, wide[d] / wide[d].iloc[:C.TREAT_DAY].mean(), color="#bbb", lw=0.7)
    ax.plot(wide.index, y / y.iloc[:C.TREAT_DAY].mean(), color="#d62728", lw=2, label=f"Treated ({C.TREATED_MARKET})")
    ax.plot(wide.index, naive / y.iloc[:C.TREAT_DAY].mean(), color="#1f77b4", lw=1.6, ls="--", label="Naive donor mean")
    ax.axvline(C.TREAT_DAY, color="k", ls=":", label="Dynamic pricing launch")
    ax.set_title("Revenue indexed to pre-period mean - treated vs donor pool")
    ax.set_xlabel("Day index"); ax.set_ylabel("Revenue index"); ax.legend()
    fig.savefig(C.FIG_DIR / "baseline_trajectories.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # 2. confounder: competitor price
    comp = df.pivot(index="day_index", columns="market_id", values="competitor_price")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(comp.index, comp[donors].mean(axis=1), color="#7f7f7f", label="Donor mean")
    ax.plot(comp.index, comp[C.TREATED_MARKET], color="#d62728", label=f"Treated ({C.TREATED_MARKET})")
    ax.axvline(C.TREAT_DAY, color="k", ls=":")
    ax.set_title("Competitor price - note the hike just before launch (confounder)")
    ax.set_xlabel("Day index"); ax.set_ylabel("Competitor price"); ax.legend()
    fig.savefig(C.FIG_DIR / "confounder_competitor_price.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # 3. pre-period windows
    n_fit = int(C.TREAT_DAY * C.FIT_FRACTION)
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(y.index, y, color="#d62728")
    ax.axvspan(0, n_fit, color="#2ca02c", alpha=0.12, label="Fit window")
    ax.axvspan(n_fit, C.TREAT_DAY, color="#ff7f0e", alpha=0.15, label="Holdout window")
    ax.axvspan(C.TREAT_DAY, y.index.max(), color="#1f77b4", alpha=0.12, label="Post (treatment)")
    ax.set_title("Period split for the treated market"); ax.legend(loc="upper left")
    fig.savefig(C.FIG_DIR / "period_split.png", dpi=150, bbox_inches="tight"); plt.close(fig)
