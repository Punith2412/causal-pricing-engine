"""Causal DAG (DoWhy) - assumed relationships, confounders, and identification."""
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
from dowhy import CausalModel

from . import config as C

T, Y = C.TREATMENT_COL, C.OUTCOME_COL

# (cause, effect, rationale)  -> also exported to reports/dag_assumptions.md
EDGES = [
    (T, Y, "Dynamic pricing change moves revenue (the effect we want)"),
    ("competitor_price", T, "Pricing change was launched in response to competitor pricing"),
    ("competitor_price", Y, "Competitor price shifts demand toward/away from us"),
    ("log_population", "marketing_spend", "Bigger markets get bigger marketing budgets"),
    ("log_population", Y, "Market size drives baseline demand"),
    ("log_population", T, "Treated market was chosen partly on size"),
    ("avg_income", Y, "Income level shifts spend per order"),
    ("avg_income", "competitor_price", "Competitors price to local income"),
    ("marketing_spend", Y, "Marketing drives demand"),
    ("is_weekend", Y, "Weekly seasonality"),
    ("is_weekend", "marketing_spend", "Spend is scheduled around weekly demand"),
    ("is_weekend", "competitor_price", "Competitors run weekend promos"),
    ("day_index", T, "Treatment switches on at a calendar date"),
    ("day_index", Y, "Trend / long-run seasonality"),
    ("day_index", "competitor_price", "Competitor price drifts over time"),
]

ASSUMPTIONS = [
    "SUTVA is violated by design: same-region neighbours (is_neighbor=1) receive spillover, so they are excluded from the donor pool.",
    "No unmeasured confounders affect both pricing launch and revenue beyond the nodes shown.",
    "Parallel-trends-style assumption: donor markets share the treated market's pre-period dynamics (tested in Week 2 via MSPE).",
    "No anticipation: revenue did not change before the launch date.",
]


def build_graph() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_edges_from([(a, b) for a, b, _ in EDGES])
    assert nx.is_directed_acyclic_graph(g), "graph has a cycle"
    return g


def build_model(df: pd.DataFrame) -> CausalModel:
    g = build_graph()
    gml = "\n".join(nx.generate_gml(g))
    return CausalModel(data=df, treatment=T, outcome=Y, graph=gml)


def identify(df: pd.DataFrame):
    model = build_model(df)
    estimand = model.identify_effect(proceed_when_unidentifiable=False)
    (C.REPORT_DIR).mkdir(parents=True, exist_ok=True)
    (C.REPORT_DIR / "identified_estimand.txt").write_text(str(estimand), encoding="utf-8")
    adj = estimand.get_backdoor_variables()
    return model, estimand, sorted(adj)


def draw(path=None):
    g = build_graph()
    layers = {
        0: ["log_population", "avg_income", "is_weekend", "day_index"],
        1: ["competitor_price", "marketing_spend"],
        2: [T],
        3: [Y],
    }
    pos = {}
    for x, nodes in layers.items():
        for i, n in enumerate(nodes):
            pos[n] = (x * 3, -(i - (len(nodes) - 1) / 2) * 1.6)
    def color(n):
        if n == T: return "#d62728"
        if n == Y: return "#1f77b4"
        return "#ff7f0e" if n in ("competitor_price", "marketing_spend") else "#7f7f7f"
    colors = [color(n) for n in g.nodes]
    labels = {n: n.replace("_", "\n") for n in g.nodes}
    fig, ax = plt.subplots(figsize=(14, 8))
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=6500)
    nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=8, font_color="white", font_weight="bold")
    nx.draw_networkx_edges(g, pos, ax=ax, arrows=True, arrowsize=16, edge_color="#666",
                           node_size=6500, width=1.1)
    ax.set_title("Causal DAG - dynamic pricing -> revenue\n(red = treatment, blue = outcome, orange = confounders, grey = exogenous)")
    ax.axis("off")
    path = path or C.FIG_DIR / "dag.png"
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def write_assumptions():
    lines = ["# DAG assumptions\n", "## Edges\n", "| Cause | Effect | Why |", "|---|---|---|"]
    lines += [f"| `{a}` | `{b}` | {why} |" for a, b, why in EDGES]
    lines += ["\n## Key assumptions\n"] + [f"{i}. {a}" for i, a in enumerate(ASSUMPTIONS, 1)]
    (C.REPORT_DIR / "dag_assumptions.md").write_text("\n".join(lines) + "\n")
