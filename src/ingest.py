"""Load, validate, clean, and merge the three raw sources into one balanced panel."""
import json
import numpy as np
import pandas as pd

from . import config as C

REQUIRED = {
    "transactions": ["market_id", "date", "orders", "avg_price", "revenue", "marketing_spend"],
    "competitor_pricing": ["market_id", "date", "competitor_price"],
    "market_metadata": ["market_id", "region", "population", "avg_income",
                        "base_price", "is_treated", "is_neighbor"],
}


def _load(name):
    df = pd.read_csv(C.RAW_DIR / f"{name}.csv")
    missing = set(REQUIRED[name]) - set(df.columns)
    if missing:
        raise ValueError(f"{name}.csv missing columns: {sorted(missing)}")
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"])
    return df


def ingest():
    tx, comp, meta = (_load(n) for n in ("transactions", "competitor_pricing", "market_metadata"))
    qa = {"rows_raw": {"transactions": len(tx), "competitor_pricing": len(comp)}}

    # 1. duplicates
    qa["duplicate_rows_removed"] = int(tx.duplicated(["market_id", "date"]).sum())
    tx = tx.drop_duplicates(["market_id", "date"]).copy()
    comp = comp.drop_duplicates(["market_id", "date"]).copy()

    # 2. missing competitor prices: forward-fill within market (max 3 days), then fail loudly
    qa["competitor_price_nulls_before"] = int(comp.competitor_price.isna().sum())
    comp = comp.sort_values(["market_id", "date"])
    comp["competitor_price"] = comp.groupby("market_id")["competitor_price"].transform(
        lambda s: s.ffill(limit=3).bfill(limit=3))
    qa["competitor_price_nulls_after"] = int(comp.competitor_price.isna().sum())

    # 3. merge
    df = (tx.merge(comp, on=["market_id", "date"], how="inner", validate="one_to_one")
            .merge(meta, on="market_id", how="left", validate="many_to_one"))

    # 4. feature engineering used by the DAG
    df = df.sort_values(["market_id", "date"]).reset_index(drop=True)
    start = df.date.min()
    df["day_index"] = (df.date - start).dt.days
    df["is_weekend"] = (df.date.dt.day_of_week >= 5).astype(int)
    df["log_population"] = np.log(df.population)
    df["price_gap"] = df.competitor_price / df.avg_price - 1
    df[C.TREATMENT_COL] = ((df.is_treated == 1) & (df.day_index >= C.TREAT_DAY)).astype(int)

    # 5. integrity checks
    n_days = df.day_index.nunique()
    counts = df.groupby("market_id").size()
    assert (counts == n_days).all(), "panel is not balanced"
    assert df[C.CONFOUNDERS + [C.OUTCOME_COL]].notna().all().all(), "nulls remain after cleaning"
    assert (df[C.OUTCOME_COL] > 0).all(), "non-positive revenue found"
    assert df.is_treated.groupby(df.market_id).first().sum() == 1, "need exactly one treated market"

    qa.update({
        "markets": int(df.market_id.nunique()),
        "days": int(n_days),
        "date_range": [str(df.date.min().date()), str(df.date.max().date())],
        "rows_clean": int(len(df)),
        "panel_balanced": True,
    })
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROC_DIR / "panel.csv", index=False)
    (C.REPORT_DIR / "data_quality.json").write_text(json.dumps(qa, indent=2))
    return df, qa
