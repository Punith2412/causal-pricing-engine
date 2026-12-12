import json
import networkx as nx
import pytest

from src import config as C
from src.data_generator import write_raw
from src.ingest import ingest
from src.dag import build_graph, identify
from src.split import run_split


@pytest.fixture(scope="module")
def panel():
    write_raw()
    df, qa = ingest()
    return df, qa


def test_panel_balanced_and_clean(panel):
    df, qa = panel
    assert len(df) == C.N_MARKETS * C.N_DAYS
    assert not df.duplicated(["market_id", "date"]).any()
    assert df[C.CONFOUNDERS + [C.OUTCOME_COL]].notna().all().all()
    assert qa["duplicate_rows_removed"] > 0 and qa["competitor_price_nulls_after"] == 0


def test_single_treated_unit_and_timing(panel):
    df, _ = panel
    treated = df[df[C.TREATMENT_COL] == 1]
    assert treated.market_id.unique().tolist() == [C.TREATED_MARKET]
    assert treated.day_index.min() == C.TREAT_DAY


def test_dag_is_acyclic_and_has_effect_edge():
    g = build_graph()
    assert nx.is_directed_acyclic_graph(g)
    assert g.has_edge(C.TREATMENT_COL, C.OUTCOME_COL)


def test_dowhy_identifies_backdoor(panel):
    df, _ = panel
    _, _, adj = identify(df)
    assert "competitor_price" in adj


def test_split_no_leakage_and_donor_pool(panel):
    df, _ = panel
    info, _ = run_split(df)
    pre = __import__("pandas").read_csv(C.PROC_DIR / "pre_period.csv")
    post = __import__("pandas").read_csv(C.PROC_DIR / "post_period.csv")
    assert pre.day_index.max() < post.day_index.min()
    assert C.TREATED_MARKET not in info["donor_pool"]
    assert not set(C.NEIGHBOR_MARKETS) & set(info["donor_pool"])
    assert info["fit_days"] + info["holdout_days"] == info["pre_days"]


def test_ground_truth_positive():
    truth = json.loads((C.RAW_DIR / "ground_truth.json").read_text())
    assert truth["true_att_pct"] > 0
