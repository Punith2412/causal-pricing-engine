"""Synthetic regional marketplace data with a KNOWN causal effect.

Why synthetic: real pricing data is proprietary. A known ground truth lets the
team validate Weeks 2-4 (synthetic control, DML, ATE/CATE) against the truth.

Built-in realism:
  * confounding   - competitor raises price shortly before our pricing change
  * heterogeneity - larger lift on weekends (CATE signal)
  * spillover     - same-region neighbours lose a little demand (SUTVA violation)
  * dirty data    - a few NaNs and duplicate rows to exercise ingestion
"""
import json
import numpy as np
import pandas as pd

from . import config as C


def generate(seed: int = C.SEED):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(C.START_DATE, periods=C.N_DAYS, freq="D")
    t = np.arange(C.N_DAYS)
    ids = [f"M{i:02d}" for i in range(1, C.N_MARKETS + 1)]
    regions = ["North", "South", "East", "West", "Central"]

    # ---- market metadata (M01-M04 share a region by construction) ----
    region = ["North"] * 4 + [regions[i % 5] for i in range(C.N_MARKETS - 4)]
    meta = pd.DataFrame({
        "market_id": ids,
        "region": region,
        "population": rng.lognormal(12.0, 0.35, C.N_MARKETS).round(0),
        "avg_income": rng.normal(55_000, 9_000, C.N_MARKETS).round(0),
        "base_price": rng.normal(100, 8, C.N_MARKETS).round(2),
    })
    meta["is_treated"] = (meta.market_id == C.TREATED_MARKET).astype(int)
    meta["is_neighbor"] = meta.market_id.isin(C.NEIGHBOR_MARKETS).astype(int)

    # ---- shared time components ----
    season = 0.12 * np.sin(2 * np.pi * t / 7) + 0.08 * np.sin(2 * np.pi * t / 90)
    national = np.zeros(C.N_DAYS)
    for i in range(1, C.N_DAYS):
        national[i] = 0.97 * national[i - 1] + rng.normal(0, 0.01)
    is_weekend = (dates.day_of_week >= 5).astype(int)

    rows_tx, rows_comp = [], []
    for _, m in meta.iterrows():
        mid = m.market_id
        # competitor price: random walk around our base price
        comp = np.zeros(C.N_DAYS)
        for i in range(1, C.N_DAYS):
            comp[i] = 0.95 * comp[i - 1] + rng.normal(0, 0.006)
        comp_price = m.base_price * (1.02 + comp + 0.01 * season)
        if m.is_treated or m.is_neighbor:          # confounder: competitor hike before launch
            comp_price = comp_price * np.where(t >= C.TREAT_DAY - 5, 1 + C.COMPETITOR_STEP, 1.0)

        own_price = m.base_price * (1 + rng.normal(0, 0.004, C.N_DAYS))
        mkt = m.population * 0.002 * (1 + season + rng.normal(0, 0.08, C.N_DAYS))
        mkt = np.clip(mkt, 1, None)

        mnoise = np.zeros(C.N_DAYS)
        for i in range(1, C.N_DAYS):
            mnoise[i] = 0.8 * mnoise[i - 1] + rng.normal(0, 0.03)

        log_orders = (np.log(m.population * 0.004) + season + national
                      + 0.35 * np.log(mkt / mkt.mean())
                      + 1.2 * (np.log(comp_price) - np.log(own_price))
                      + 0.2 * (m.avg_income - 55_000) / 55_000
                      + mnoise)
        orders_cf = np.exp(log_orders)
        revenue_cf = orders_cf * own_price           # counterfactual: no pricing change

        effect = np.zeros(C.N_DAYS)
        if m.is_treated:
            ramp = np.clip((t - C.TREAT_DAY + 1) / C.RAMP_DAYS, 0, 1)
            lift = np.where(is_weekend == 1, C.TRUE_LIFT_WEEKEND, C.TRUE_LIFT_WEEKDAY)
            effect = ramp * lift * (t >= C.TREAT_DAY)
        elif m.is_neighbor:
            effect = np.where(t >= C.TREAT_DAY, C.SPILLOVER_EFFECT, 0.0)

        revenue = revenue_cf * np.exp(effect)
        orders = orders_cf * np.exp(effect) * rng.normal(1, 0.01, C.N_DAYS)

        rows_tx.append(pd.DataFrame({
            "market_id": mid, "date": dates, "orders": orders.round(1),
            "avg_price": own_price.round(2), "revenue": revenue.round(2),
            "marketing_spend": mkt.round(2), "revenue_counterfactual": revenue_cf.round(2),
        }))
        rows_comp.append(pd.DataFrame({
            "market_id": mid, "date": dates, "competitor_price": comp_price.round(2),
        }))

    tx = pd.concat(rows_tx, ignore_index=True)
    comp = pd.concat(rows_comp, ignore_index=True)

    # ---- ground truth (kept apart; never used for model fitting) ----
    gt = tx[tx.market_id == C.TREATED_MARKET].copy()
    gt = gt[gt.date >= dates[C.TREAT_DAY]]
    truth = {
        "treated_market": C.TREATED_MARKET,
        "treatment_date": str(dates[C.TREAT_DAY].date()),
        "true_att_abs_per_day": round(float((gt.revenue - gt.revenue_counterfactual).mean()), 2),
        "true_att_pct": round(float((gt.revenue / gt.revenue_counterfactual - 1).mean() * 100), 2),
        "weekday_lift_pct_at_full_ramp": C.TRUE_LIFT_WEEKDAY * 100,
        "weekend_lift_pct_at_full_ramp": C.TRUE_LIFT_WEEKEND * 100,
        "neighbor_spillover_pct": C.SPILLOVER_EFFECT * 100,
        "note": "Validation only. Do NOT use in training or feature building.",
    }

    # ---- daily truth for treated + neighbour markets (validation only) ----
    truth_daily = tx[tx.market_id.isin([C.TREATED_MARKET] + C.NEIGHBOR_MARKETS)][
        ["market_id", "date", "revenue", "revenue_counterfactual"]].copy()
    truth_daily["day_index"] = (truth_daily.date - dates[0]).dt.days
    truth_daily["is_weekend"] = (truth_daily.date.dt.day_of_week >= 5).astype(int)

    # ---- strip counterfactual from the 'observable' transactions file ----
    tx_obs = tx.drop(columns="revenue_counterfactual")

    # ---- inject realistic dirt ----
    comp.loc[rng.choice(len(comp), int(0.005 * len(comp)), replace=False), "competitor_price"] = np.nan
    tx_obs = pd.concat([tx_obs, tx_obs.sample(5, random_state=seed)], ignore_index=True)

    return meta, tx_obs, comp, truth, truth_daily


def write_raw():
    meta, tx, comp, truth, truth_daily = generate()
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    meta.to_csv(C.RAW_DIR / "market_metadata.csv", index=False)
    tx.to_csv(C.RAW_DIR / "transactions.csv", index=False)
    comp.to_csv(C.RAW_DIR / "competitor_pricing.csv", index=False)
    (C.RAW_DIR / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    truth_daily.to_csv(C.RAW_DIR / "ground_truth_daily.csv", index=False)
    return truth
