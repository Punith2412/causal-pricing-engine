"""Week 2: Synthetic Control - fit on days 0-95, validate on 96-119."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config as C

def fit_weights(treated_pre, donors_pre):
    """Find non-negative donor weights summing to 1."""
    donors_pre = np.asarray(donors_pre, dtype=float) 
    treated_pre = np.asarray(treated_pre, dtype=float) 
    scale = np.std(treated_pre) or 1.0
    donors_pre = donors_pre / scale 
    treated_pre = treated_pre / scale
    n_donors = donors_pre.shape[1]

    if n_donors == 0:
        raise ValueError("No eligible donor markets found.")

    # Scale the outcome to improve numerical stability.
    scale = max(float(np.std(treated_pre)), 1.0)
    treated_scaled = treated_pre / scale
    donors_scaled = donors_pre / scale

    x0 = np.ones(n_donors) / n_donors

    def loss(w):
        pred = donors_scaled @ w
        return float(np.mean((treated_scaled - pred) ** 2))

    cons = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }
    bounds = [(0, 1)] * n_donors

    res = minimize(
        loss,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 2000, "ftol": 1e-10}
    )

    if not res.success:
        raise RuntimeError(f"Optimization failed: {res.message}")

    return res.x

def run_synthetic_control():
    pre = pd.read_csv(C.PROC_DIR / "pre_period.csv")
    wide = pre.pivot(index="day_index", columns="market_id", values=C.OUTCOME_COL)
    y = wide[C.TREATED_MARKET].values

    # Donor pool: exclude neighbours, keep only eligible markets
    donors = [m for m in wide.columns if m != C.TREATED_MARKET]
    meta = pre.groupby("market_id")[["is_neighbor"]].first()
    donors = [m for m in donors if meta.loc[m, "is_neighbor"] == 0]

    n_fit = int(C.TREAT_DAY * C.FIT_FRACTION)
    y_fit, y_hold = y[:n_fit], y[n_fit:C.TREAT_DAY]
    donors_fit = wide[donors].values[:n_fit]
    donors_hold = wide[donors].values[n_fit:C.TREAT_DAY]

    weights = fit_weights(y_fit, donors_fit)

    pred_fit = donors_fit @ weights
    pred_hold = donors_hold @ weights
    mspe_fit = float(np.mean((y_fit - pred_fit) ** 2))
    mspe_hold = float(np.mean((y_hold - pred_hold) ** 2))

    print("Donors:", donors)
    print("Weights:", dict(zip(donors, np.round(weights, 3))))
    print(f"MSPE fit (0-{n_fit-1}): {mspe_fit:.2f}")
    print(f"MSPE holdout ({n_fit}-{C.TREAT_DAY-1}): {mspe_hold:.2f}")
    return dict(zip(donors, weights)), mspe_fit, mspe_hold

if __name__ == "__main__":
    run_synthetic_control()