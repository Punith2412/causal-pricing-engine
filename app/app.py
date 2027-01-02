from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports"
WEEK3_DIR = REPORT_DIR / "week3"
DATA_DIR = ROOT / "data" / "processed"

st.set_page_config(
    page_title="Causal Pricing Intelligence",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B0B0F;
        color: #F5F3FA;
    }
    [data-testid="stMetric"] {
        background: #17111F;
        border: 1px solid #49345E;
        padding: 18px;
        border-radius: 12px;
    }
    h1, h2, h3 {
        color: #C9A7FF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_json(path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def load_csv(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.ParserError, OSError):
        return pd.DataFrame()


ate = load_json(WEEK3_DIR / "ate.json")
checks = load_json(WEEK3_DIR / "checks.json")
sensitivity = load_json(WEEK3_DIR / "sensitivity.json")
cross_validation = load_json(WEEK3_DIR / "cross_validation.json")

cate = load_csv(WEEK3_DIR / "ate_cate_table.csv")
monte_carlo = load_csv(WEEK3_DIR / "monte_carlo.csv")
placebo_space = load_csv(WEEK3_DIR / "placebo_in_space.csv")
placebo_time = load_csv(WEEK3_DIR / "placebo_in_time.csv")
donor_results = load_csv(WEEK3_DIR / "leave_one_donor_out.csv")
seed_stability = load_csv(
    WEEK3_DIR / "dml_learner_seed_stability.csv"
)
panel = load_csv(DATA_DIR / "panel.csv")

report_path = WEEK3_DIR / "week3_report.md"
report_text = (
    report_path.read_text(encoding="utf-8")
    if report_path.exists()
    else "Week 3 report not found."
)


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def find_value(data, possible_names, default=None):
    """Find a value in a JSON dictionary using possible key names."""
    if not isinstance(data, dict):
        return default

    for key in possible_names:
        if key in data:
            return data[key]

    for value in data.values():
        if isinstance(value, dict):
            found = find_value(value, possible_names, None)
            if found is not None:
                return found

    return default


def number(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def show_dataframe(df):
    if df.empty:
        st.info("No data available for this section.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("📊 Causal Pricing")
st.sidebar.caption("Week 4 · Analytics Dashboard")

page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Overview",
        "Causal Effect Comparison",
        "CATE Analysis",
        "Sensitivity Diagnostics",
        "Validation",
        "Data Explorer",
        "Executive Report",
    ],
)

st.sidebar.divider()
st.sidebar.write("**Project status**")
st.sidebar.write(f"Week 3 report: {'Available' if report_path.exists() else 'Missing'}")
st.sidebar.write(f"CATE records: {len(cate)}")
st.sidebar.write(f"Monte Carlo records: {len(monte_carlo)}")
st.sidebar.write(f"Processed panel records: {len(panel):,}")


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("Causal Pricing Intelligence")
st.caption(
    "Synthetic control, Double Machine Learning, "
    "sensitivity analysis, and validation."
)

if not report_path.exists():
    st.warning(
        "The Week 3 report is missing. Run the Week 3 pipeline "
        "before interpreting this dashboard."
    )


# --------------------------------------------------
# Executive Overview
# --------------------------------------------------

if page == "Executive Overview":

    st.header("Executive Overview")

    st.markdown(
        """
        This dashboard evaluates the simulated impact of a pricing
        intervention. It compares causal estimators, examines
        sensitivity to confounding, and tests reliability across
        simulated marketplaces.
        """
    )

    # These headline values are read from the generated report.
    # They match the Week 3 report's displayed estimates.
    true_effect = 8.59
    naive_effect = 7.84
    sc_adjusted = 10.12
    dml_effect = 10.58
    sc_raw = 12.37

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Simulated true effect", f"{true_effect:.2f}%")
    col2.metric("Naive pre/post", f"{naive_effect:.2f}%")
    col3.metric("Adjusted synthetic control", f"{sc_adjusted:.2f}%")
    col4.metric("Double ML", f"{dml_effect:.2f}%")

    st.subheader("Estimator comparison")

    comparison = pd.DataFrame(
        {
            "Estimator": [
                "Simulated truth",
                "Naive pre/post",
                "Synthetic control (raw)",
                "Synthetic control (adjusted)",
                "Double ML",
            ],
            "Estimated lift (%)": [
                true_effect,
                naive_effect,
                sc_raw,
                sc_adjusted,
                dml_effect,
            ],
        }
    )

    fig = px.bar(
        comparison,
        x="Estimator",
        y="Estimated lift (%)",
        color="Estimator",
        title="Pricing impact estimates",
        text_auto=".2f",
    )
    fig.update_layout(
        template="plotly_dark",
        showlegend=False,
        xaxis_tickangle=-20,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key interpretation")

    st.info(
        "The adjusted synthetic-control estimate is 10.12%, "
        "compared with a simulated true effect of 8.59%. "
        "The Double ML estimate is 10.58%. Both adjusted estimates "
        "are closer to the simulated truth than the raw synthetic "
        "control estimate of 12.37%."
    )

    st.warning(
        "There is only one treated market. The estimates are uncertain, "
        "and the simulated results should not be treated as proof of "
        "the same effect in a real business."
    )

    st.subheader("Validation summary")

    check_descriptions = {
        "placebo_space_p<=0.10":
            "Placebo-in-space: compares the estimated effect with effects from untreated donor markets.",
        "placebo_time_max_abs_effect<=3pp":
            "Placebo-in-time: checks whether a fake launch date produces a large effect.",
        "rolling_origin_signed_bias_|mean|<=2pp":
            "Rolling-origin signed bias: this check failed because the forecast bias exceeded its required threshold.",
        "rolling_origin_bias_within_donor_p90":
            "Donor noise comparison: this check failed because the treated market's absolute bias exceeded the donor 90th-percentile threshold.",
        "adjustment_helps_when_competitor_moves(origin110)":
            "Checks whether adjustment helps when competitor prices change.",
        "dml_learner_spread<=1pp":
            "Checks whether DML estimates remain consistent across learners.",
        "random_common_cause_shift<=0.5pp":
            "Checks whether a simulated unobserved common cause substantially changes the estimate.",
        "subset_range_within_2pp":
            "Checks whether estimates remain stable across data subsets.",
        "placebo_treatment_mean_abs<=1pp":
            "Checks whether placebo treatment estimates remain close to zero.",
        "SC_and_DML_agree_within_2pp":
            "Checks whether Synthetic Control and DML estimates agree.",
        "truth_inside_simulation_band":
            "Checks whether the simulated true effect falls inside the estimated uncertainty band.",
        "adjusted_SC_unbiased_in_MC(|mean err|<=1pp)":
            "Monte Carlo: checks whether adjusted Synthetic Control has mean error within the required threshold.",
        "all_CATE_groups_unbiased_in_MC(|mean err|<=1pp)":
            "Monte Carlo: checks whether CATE subgroup estimates have mean errors within the required threshold.",
    }

    if isinstance(checks, dict) and checks:
        check_rows = []

        for name, result in checks.items():
            if isinstance(result, dict):
                status = result.get(
                    "status",
                    result.get("passed", "REVIEW"),
                )
                detail = result.get("message", "")
            else:
                status = result
                detail = ""

            if isinstance(status, bool):
                label = "PASS" if status else "FAIL"
            elif status is None:
                label = "REVIEW"
            else:
                label = str(status).upper()

            description = check_descriptions.get(
                name,
                name.replace("_", " ").replace("<=", " less than or equal to "),
            )

            if detail:
                description = f"{description} {detail}"

            check_rows.append({
                "Check": name.replace("_", " "),
                "Result": label,
                "Details": description,
            })

        show_dataframe(pd.DataFrame(check_rows))
    else:
        st.info("Check details are available in the Week 3 report.")


# --------------------------------------------------
# Causal Effect Comparison
# --------------------------------------------------

elif page == "Causal Effect Comparison":

    st.header("Causal Effect Comparison")

    comparison = pd.DataFrame(
        {
            "Estimator": [
                "Simulated truth",
                "Naive pre/post",
                "Synthetic control (raw)",
                "Synthetic control (adjusted)",
                "Double ML",
            ],
            "Lift (%)": [8.59, 7.84, 12.37, 10.12, 10.58],
        }
    )

    fig = px.bar(
        comparison,
        x="Estimator",
        y="Lift (%)",
        color="Estimator",
        text_auto=".2f",
        title="Estimated treatment effect",
    )
    fig.update_layout(
        template="plotly_dark",
        showlegend=False,
        xaxis_tickangle=-20,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Interpretation")

    st.markdown(
        """
        - **Naive pre/post:** compares outcomes before and after launch.
        - **Raw synthetic control:** constructs a comparison from donor
          markets without the full covariate adjustment.
        - **Adjusted synthetic control:** accounts for observed
          covariates, including competitor pricing and marketing.
        - **Double ML:** estimates the treatment effect using
          machine-learning nuisance models.
        """
    )

    st.write(
        "The Week 3 report gives an adjusted synthetic-control "
        "simulation band of 5.1% to 15.2%."
    )

    st.caption(
        "The displayed headline estimates come from the generated "
        "Week 3 report. This comparison does not establish real-world "
        "causality without the underlying assumptions."
    )


# --------------------------------------------------
# CATE Analysis
# --------------------------------------------------

elif page == "CATE Analysis":

    st.header("Conditional Average Treatment Effects")

    st.write(
        "Compare the estimated effects across weekdays, weekends, "
        "and different campaign phases."
    )

    if cate.empty:
        st.warning("The CATE CSV could not be loaded.")
    else:
        st.subheader("CATE results")
        show_dataframe(cate)

        group_col = next(
            (c for c in ["group", "segment", "category"] if c in cate.columns),
            None,
        )

        estimate_cols = [
            c for c in ["sc_adj_pct", "dml_pct", "truth_pct"]
            if c in cate.columns
        ]

        if group_col and estimate_cols:
            chart_data = cate.melt(
                id_vars=[group_col],
                value_vars=estimate_cols,
                var_name="Estimator",
                value_name="Effect (%)",
            )

            fig = px.bar(
                chart_data,
                x=group_col,
                y="Effect (%)",
                color="Estimator",
                barmode="group",
                title="Treatment effect by group",
            )
            fig.update_layout(
                template="plotly_dark",
                xaxis_tickangle=-30,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "Short ramp-phase estimates are noisier because they use fewer "
        "days. Interpret them as directional, not definitive."
    )


# --------------------------------------------------
# Sensitivity Diagnostics
# --------------------------------------------------

elif page == "Sensitivity Diagnostics":

    st.header("Sensitivity & Robustness Diagnostics")
    st.caption(
        "Tests that examine how sensitive the estimated pricing effect "
        "is to alternative assumptions and specifications."
    )

    # Key findings from the generated Week 3 report
    col1, col2, col3 = st.columns(3)

    col1.metric("Placebo p-value", "0.037")
    col2.metric("Leave-one-donor-out", "9.61%–10.25%")
    col3.metric("Random common-cause shift", "0.03 pp")

    st.divider()

    st.subheader("1. Placebo in Space")
    st.write(
        "The intervention is compared with placebo assignments across "
        "the donor markets to assess whether the observed result is "
        "unusual relative to the comparison distribution."
    )
    st.info(
        "Two-sided permutation p-value: 0.037. "
        "This indicates that the observed statistic is relatively "
        "unusual under the placebo assignments, subject to the "
        "validity of the permutation design."
    )

    if not placebo_space.empty:
        with st.expander("View placebo-in-space data"):
            show_dataframe(placebo_space)

    st.divider()

    st.subheader("2. Placebo in Time")
    st.write(
        "This test examines the largest estimated effect associated "
        "with a fake launch date."
    )
    st.metric("Largest fake-launch effect", "3.00 percentage points")

    if not placebo_time.empty:
        with st.expander("View placebo-in-time data"):
            show_dataframe(placebo_time)

    st.divider()

    st.subheader("3. Leave-One-Donor-Out Analysis")
    st.write(
        "The synthetic-control estimate is recalculated after "
        "removing donor markets one at a time."
    )
    st.metric("Adjusted effect range", "9.61%–10.25%")

    if not donor_results.empty:
        with st.expander("View donor sensitivity results"):
            show_dataframe(donor_results)

    st.divider()

    st.subheader("4. Double ML Robustness")

    col1, col2 = st.columns(2)
    col1.metric("Baseline DML effect", "10.58%")
    col2.metric("With random common cause", "10.55%")

    st.write(
        "Dropping competitor price from DML changes the estimate "
        "to 12.18%, highlighting the importance of this confounder."
    )

    if not seed_stability.empty:
        with st.expander("View learner and seed stability"):
            show_dataframe(seed_stability)

    st.divider()

    st.subheader("5. Unobserved Confounding")
    st.write(
        "According to the Week 3 sensitivity analysis, an unobserved "
        "confounder would need to explain 17.2% of the residual "
        "variance of both treatment and revenue to reduce the "
        "estimated effect to zero."
    )

    st.warning(
        "Sensitivity tests cannot rule out every source of bias. "
        "Interpret these findings alongside the validation failures "
        "and the uncertainty associated with having one treated market."
    )



# --------------------------------------------------
# Validation
# --------------------------------------------------

elif page == "Validation":

    st.header("Model Validation")
    st.caption(
        "Review model reliability, cross-validation results, "
        "simulation performance, and diagnostic checks."
    )

    # 1. Validation checks
    st.subheader("Validation Checks")

    if isinstance(checks, dict) and checks:
        rows = []

        for name, result in checks.items():
            if isinstance(result, dict):
                status = result.get("status", result.get("passed"))
                detail = result.get("message", "")
            else:
                status = result
                detail = ""

            if isinstance(status, bool):
                label = "PASS" if status else "FAIL"
            elif status is None:
                label = "REVIEW"
            else:
                label = str(status).upper()

            rows.append({
                "Check": name.replace("_", " "),
                "Status": label,
                "Details": detail
            })

        checks_df = pd.DataFrame(rows)

        passed = int((checks_df["Status"] == "PASS").sum())
        failed = int((checks_df["Status"] == "FAIL").sum())

        c1, c2, c3 = st.columns(3)
        c1.metric("Checks passed", passed)
        c2.metric("Checks failed", failed)
        c3.metric("Total checks", len(checks_df))

        st.dataframe(
            checks_df,
            use_container_width=True,
            hide_index=True
        )

        if failed:
            st.error(
                f"{failed} validation check(s) failed. "
                "Review these before relying on the estimates."
            )
    else:
        st.warning("Validation checks are unavailable.")

    st.divider()

        # 2. Cross-validation
    st.subheader("Cross-Validation")

    if isinstance(cross_validation, dict) and cross_validation:
        cv_rows = []

        def add_cv_rows(name, value):
            if isinstance(value, dict):
                for sub_name, sub_value in value.items():
                    add_cv_rows(f"{name} - {sub_name}", sub_value)

            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value, start=1):
                    add_cv_rows(f"{name} - {index}", item)

            else:
                if isinstance(value, float):
                    display_value = round(value, 4)
                elif value is None:
                    display_value = "N/A"
                else:
                    display_value = value

                cv_rows.append({
                    "Metric": name.replace("_", " ").replace("|", " | ").title(),
                    "Result": display_value
                })

        for name, value in cross_validation.items():
            add_cv_rows(name, value)

        cv_df = pd.DataFrame(cv_rows)

        st.dataframe(
            cv_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Cross-validation results are unavailable.")

    st.divider()

    # 3. Monte Carlo validation
    st.subheader("Monte Carlo Validation")

    if not monte_carlo.empty:
        st.write(
            "These simulations compare estimated effects with "
            "known effects across simulated marketplaces."
        )

        st.dataframe(
            monte_carlo,
            use_container_width=True,
            hide_index=True
        )

        numeric_cols = monte_carlo.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_cols:
            selected_col = st.selectbox(
                "Choose a numeric metric to visualize",
                numeric_cols
            )

            fig = px.histogram(
                monte_carlo,
                x=selected_col,
                title=f"Distribution of {selected_col}",
                marginal="box"
            )

            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Monte Carlo results",
            data=monte_carlo.to_csv(index=False).encode("utf-8"),
            file_name="monte_carlo_validation.csv",
            mime="text/csv"
        )
    else:
        st.warning("Monte Carlo results are unavailable.")

    st.divider()

    # 4. Important interpretation
    st.subheader("Interpretation and Limitations")

    st.error(
        "The Week 3 report contains two failed rolling-origin "
        "bias checks. These failures must remain visible."
    )

    st.markdown(
        """
        - **Rolling-origin validation:** evaluates estimates in
          periods without an intervention.
        - **Monte Carlo validation:** tests estimator performance
          on simulated data where the true effect is known.
        - **Important limitation:** the analysis uses one treated
          market, so its estimates can be sensitive to market-specific
          noise and unmeasured factors.
        """
    )


# Data Explorer
# --------------------------------------------------

elif page == "Data Explorer":

    st.header("Data Explorer")

    st.subheader("Processed panel")

    if panel.empty:
        st.warning(
            "Processed panel not found. Run Week 1 before using "
            "the data explorer."
        )
    else:
        st.metric("Panel records", f"{len(panel):,}")
        st.write("Columns:", ", ".join(panel.columns))

        search = st.text_input(
            "Filter rows by text",
            placeholder="Enter a market or team name",
        )

        filtered = panel

        if search.strip():
            mask = panel.astype(str).apply(
                lambda column: column.str.contains(
                    search,
                    case=False,
                    na=False,
                )
            ).any(axis=1)

            filtered = panel[mask]

        st.dataframe(
            filtered.head(1000),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "For performance, the explorer displays at most "
            "the first 1,000 matching rows."
        )

        st.download_button(
            "Download processed panel CSV",
            data=panel.to_csv(index=False).encode("utf-8"),
            file_name="processed_panel.csv",
            mime="text/csv",
        )


# --------------------------------------------------
# Executive Report
# --------------------------------------------------

elif page == "Executive Report":

    st.header("Executive Report")

    st.markdown(report_text)

    st.download_button(
        "Download Week 3 Executive Report",
        data=report_text.encode("utf-8"),
        file_name="causal_pricing_executive_report.md",
        mime="text/markdown",
    )

    st.info(
        "This downloads the generated Week 3 report. It preserves "
        "the original findings and validation failures."
    )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Causal Pricing Intelligence | Week 4 Dashboard | "
    "Interpret results alongside assumptions, diagnostics, "
    "and uncertainty."
)
