"""
Week 1 - Additional Data Quality and Integrity Tests.

Author: Kushal Shah
Project: Causal Pricing Engine

Validates market coverage, temporal features, transaction
reconciliation, competitor pricing and engineered features.
"""

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data_generator import write_raw
from src.ingest import ingest


@pytest.fixture(scope="module")
def qa_data():
    """Generate and load the Week 1 datasets."""

    write_raw()
    panel, _ = ingest()

    transactions = pd.read_csv(
        C.RAW_DIR / "transactions.csv",
        parse_dates=["date"],
    )

    competitor = pd.read_csv(
        C.RAW_DIR / "competitor_pricing.csv",
        parse_dates=["date"],
    )

    metadata = pd.read_csv(
        C.RAW_DIR / "market_metadata.csv"
    )

    return {
        "panel": panel,
        "transactions": transactions,
        "competitor": competitor,
        "metadata": metadata,
    }


def test_expected_market_ids(qa_data):
    """Verify that all expected markets are present."""

    panel = qa_data["panel"]
    metadata = qa_data["metadata"]

    expected = {
        f"M{i:02d}"
        for i in range(1, C.N_MARKETS + 1)
    }

    actual = set(panel["market_id"])

    assert actual == expected, (
        f"Missing markets: {expected - actual}, "
        f"Unexpected markets: {actual - expected}"
    )

    assert set(metadata["market_id"]) == expected

    assert metadata["market_id"].is_unique


def test_complete_market_date_grid(qa_data):
    """Verify every expected market-date combination."""

    panel = qa_data["panel"]

    markets = [
        f"M{i:02d}"
        for i in range(1, C.N_MARKETS + 1)
    ]

    dates = pd.date_range(
        start="2025-01-01",
        periods=C.N_DAYS,
        freq="D",
    )

    expected = pd.MultiIndex.from_product(
        [markets, dates],
        names=["market_id", "date"],
    )

    actual = pd.MultiIndex.from_frame(
        panel[["market_id", "date"]]
    )

    missing = expected.difference(actual)
    unexpected = actual.difference(expected)

    assert actual.is_unique, (
        "Duplicate market-date combinations found"
    )

    assert len(missing) == 0, (
        f"Missing combinations: {len(missing)}"
    )

    assert len(unexpected) == 0, (
        f"Unexpected combinations: {len(unexpected)}"
    )


def test_no_missing_or_blank_values(qa_data):
    """Check for missing values and blank text fields."""

    panel = qa_data["panel"]

    missing = panel.isna().sum()
    missing = missing[missing > 0]

    assert missing.empty, (
        f"Missing values detected: {missing.to_dict()}"
    )

    for column in ["market_id", "region"]:
        blanks = panel[column].str.strip().eq("").sum()

        assert blanks == 0, (
            f"Blank values detected in {column}: {blanks}"
        )


def test_day_index_consistency(qa_data):
    """Verify the day index against calendar dates."""

    panel = qa_data["panel"]

    expected = (
        panel["date"] - pd.Timestamp("2025-01-01")
    ).dt.days

    mismatches = panel["day_index"].ne(expected).sum()

    assert mismatches == 0, (
        f"Incorrect day indices: {mismatches}"
    )


def test_weekend_flag_consistency(qa_data):
    """Verify Saturday and Sunday indicators."""

    panel = qa_data["panel"]

    expected = (
        panel["date"].dt.day_of_week >= 5
    ).astype(int)

    mismatches = panel["is_weekend"].ne(expected).sum()

    assert mismatches == 0, (
        f"Incorrect weekend flags: {mismatches}"
    )


def test_transaction_reconciliation(qa_data):
    """Ensure source transaction values are preserved."""

    panel = qa_data["panel"]
    transactions = qa_data["transactions"]

    keys = ["market_id", "date"]

    fields = [
        "orders",
        "avg_price",
        "revenue",
        "marketing_spend",
    ]

    conflicts = (
        transactions.groupby(keys)[fields]
        .nunique(dropna=False)
        .gt(1)
    )

    assert not conflicts.any().any(), (
        "Conflicting duplicate transactions detected"
    )

    expected = (
        transactions
        .drop_duplicates(subset=keys)
        .set_index(keys)[fields]
        .sort_index()
    )

    actual = (
        panel
        .set_index(keys)[fields]
        .sort_index()
    )

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=False,
        check_exact=True,
    )


def test_competitor_price_reconciliation(qa_data):
    """Validate competitor price preservation and filling."""

    panel = qa_data["panel"]
    competitor = qa_data["competitor"].copy()

    keys = ["market_id", "date"]

    competitor = competitor.sort_values(keys)

    assert not competitor.duplicated(keys).any(), (
        "Duplicate competitor market-date keys detected"
    )

    competitor["forward_price"] = (
        competitor.groupby("market_id")["competitor_price"]
        .ffill(limit=3)
    )

    competitor["expected_price"] = (
        competitor.groupby("market_id")["forward_price"]
        .bfill(limit=3)
    )

    expected = (
        competitor
        .set_index(keys)["expected_price"]
        .sort_index()
    )

    actual = (
        panel
        .set_index(keys)["competitor_price"]
        .sort_index()
    )

    assert expected.index.equals(actual.index), (
        "Competitor market-date keys do not match"
    )

    assert actual.notna().all(), (
        "Missing competitor prices remain"
    )

    np.testing.assert_allclose(
        actual.to_numpy(),
        expected.to_numpy(),
        rtol=0,
        atol=1e-10,
        equal_nan=False,
    )


def test_engineered_features(qa_data):
    """Validate derived features and numerical integrity."""

    panel = qa_data["panel"]

    assert (panel["population"] > 0).all()
    assert (panel["avg_price"] > 0).all()

    expected_log_population = np.log(
        panel["population"]
    )

    expected_price_gap = (
        panel["competitor_price"] / panel["avg_price"]
    ) - 1

    np.testing.assert_allclose(
        panel["log_population"],
        expected_log_population,
        rtol=0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        panel["price_gap"],
        expected_price_gap,
        rtol=0,
        atol=1e-10,
    )

    numeric_data = panel.select_dtypes(
        include="number"
    )

    assert np.isfinite(numeric_data.to_numpy()).all(), (
        "Non-finite numerical values detected"
    )