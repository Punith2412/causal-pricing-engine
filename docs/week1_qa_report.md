# Week 1 — Data Quality and Integration QA Report

## 1. Project Information

| Field | Details |
|---|---|
| Project | Causal Inference & Synthetic Control Engine for Algorithmic Pricing |
| Organization | Zaalima Development Pvt. Ltd. |
| QA Engineer | Kushal Shah |
| Responsibility | End-to-End Integration, Testing and Quality Assurance |
| Validation Date | 23 December 2026 |
| Branch | `qa/integration-tests` |
| Baseline Commit | `5a81ba1` |
| Compatibility Fix Commit | `903bf10` |
| Overall Status | PASS with observations |

## 2. Objective

Validate the Week 1 data preparation pipeline and establish a reliable
baseline for subsequent Synthetic Control and Double Machine Learning
implementations.

Validation covers data integrity, completeness, temporal separation,
treatment assignment, donor eligibility, benchmark calculations,
feature engineering and regression testing.

## 3. Testing Environment

| Component | Version |
|---|---|
| Operating System | Windows |
| Python | 3.12.4 |
| Pandas | 3.1.2 |
| DoWhy | 0.14 |
| SciPy | 1.15.3 |
| Scikit-learn | 1.10.0 |
| pytest | 9.2.0 |

Testing was performed inside an isolated Python virtual environment.

Dependency verification completed successfully using `pip check`.

## 4. Pipeline Execution

The Week 1 pipeline was executed successfully.

```bash
python run_week1.py
```

All five execution stages completed.

| Stage | Result |
|---|---|
| Synthetic data generation | PASS |
| Data ingestion and cleaning | PASS |
| Causal DAG construction and identification | PASS |
| Temporal splitting and donor selection | PASS |
| Baseline report and plot generation | PASS |

## 5. Dataset Validation

### 5.1 Dataset Dimensions

| Dataset | Rows | Columns | Result |
|---|---:|---:|---|
| Raw transactions | 5,405 | 6 | PASS |
| Competitor pricing | 5,400 | 3 | PASS |
| Market metadata | 30 | 7 | PASS |
| Processed panel | 5,400 | 18 | PASS |
| Pre-treatment | 3,600 | 19 | PASS |
| Post-treatment | 1,800 | 19 | PASS |
| Revenue matrix | 180 | 30 | PASS |

The revenue matrix dimensions exclude the date index.

### 5.2 Data Cleaning

| Validation | Before | After | Result |
|---|---:|---:|---|
| Transaction records | 5,405 | 5,400 | PASS |
| Duplicate transaction rows | 5 | 0 | PASS |
| Missing competitor prices | 27 | 0 | PASS |

Additional validation confirmed that:

- All five duplicate transaction groups contained matching business values.
- All 27 missing competitor prices were resolved using forward filling.
- No backward filling was required for the current dataset.
- All 5,373 previously valid competitor prices were preserved.
- No missing values remained in the processed datasets.
- No duplicate market-date combinations remained in the panel.

## 6. Market and Temporal Consistency

| Test ID | Validation | Expected | Actual | Result |
|---|---|---:|---:|---|
| DQ-01 | Unique markets | 30 | 30 | PASS |
| DQ-02 | Unique calendar days | 180 | 180 | PASS |
| DQ-03 | Records per market | 180 | 180 | PASS |
| DQ-04 | Markets per day | 30 | 30 | PASS |
| DQ-05 | Market-date combinations | 5,400 | 5,400 | PASS |
| DQ-06 | Missing combinations | 0 | 0 | PASS |
| DQ-07 | Unexpected combinations | 0 | 0 | PASS |
| DQ-08 | Incorrect day indices | 0 | 0 | PASS |
| DQ-09 | Incorrect weekend flags | 0 | 0 | PASS |
| DQ-10 | Inconsistent market metadata | 0 | 0 | PASS |

Observation period: 1 January 2025 to 29 June 2025.

All markets were chronologically ordered and contained exactly
one observation per expected calendar date.

## 7. Treatment and Temporal Split Validation

| Window | Day Index | Days | Records |
|---|---|---:|---:|
| Fit | 0–95 | 96 | 2,880 |
| Holdout | 96–119 | 24 | 720 |
| Post-treatment | 120–179 | 60 | 1,800 |

| Validation | Actual | Result |
|---|---|---|
| Fit and holdout overlap | 0 days | PASS |
| Fit and post-treatment overlap | 0 days | PASS |
| Holdout and post-treatment overlap | 0 days | PASS |
| Complete calendar coverage | 180 days | PASS |
| Treated market | M01 | PASS |
| Treatment start date | 2025-05-01 | PASS |
| Active treatment observations | 60 | PASS |
| Incorrect treatment assignments | 0 | PASS |
| Incorrect treated market flags | 0 | PASS |

The original panel was independently reconstructed by combining
the pre-treatment and post-treatment datasets. Exact value
comparison passed for all original columns.

## 8. Causal DAG Validation

The following adjustment variables were identified by DoWhy:

- `competitor_price`
- `day_index`
- `log_population`

The adjustment set matched the Week 1 handover documentation.

Existing automated tests confirmed that the causal graph was
directed, acyclic and contained the intervention-to-revenue edge.

These structural checks do not establish the validity of every
underlying causal assumption.

## 9. Donor Pool Validation

| Parameter | Result |
|---|---|
| Treated market | M01 |
| Excluded spillover neighbours | M02, M03, M04 |
| Eligible donors | M05–M30 |
| Total donors | 26 |
| Duplicate donors | 0 |
| Unknown donors | 0 |
| Minimum correlation threshold | 0.0 |
| Incorrectly included donors | 0 |
| Missing eligible donors | 0 |

Donor eligibility was independently recalculated using historical
revenue correlations and market metadata.

The independently selected donor pool matched the generated
donor pool.

### Holdout Information Investigation

| Selection period | Selected donors |
|---|---:|
| Complete pre-treatment period (120 days) | 26 |
| Fit-only period (96 days) | 26 |

Both approaches selected identical donor markets for the current
dataset.

The existing selection procedure uses the entire pre-treatment
period, including holdout observations. Fit-only selection is
recommended when an independent holdout evaluation is required.

## 10. Independent Benchmark Verification

The baseline prediction was independently reconstructed using
the average eligible donor revenue and a scaling factor calculated
from the fitting period.

| Parameter | Value |
|---|---:|
| Treated market fit mean | 66,389.53 |
| Donor fit mean | 67,150.63 |
| Scaling factor | 0.988665873 |
| Fitting observations | 96 |
| Holdout observations | 24 |

| Metric | Pipeline Result | Independent Result | Status |
|---|---:|---:|---|
| Fit MSPE | 19,504,145.69 | 19,504,145.69 | PASS |
| Holdout MSPE | 35,375,067.82 | 35,375,067.82 | PASS |
| Normalized holdout RMSPE | 7.47% | 7.47% | PASS |

The independently calculated holdout RMSPE was 5,947.69.

The exported revenue matrix also matched the matrix independently
reconstructed from the processed panel.

## 11. Raw-to-Processed Data Reconciliation

Transaction records were independently deduplicated and compared
against the processed panel.

| Field | Mismatches | Result |
|---|---:|---|
| Market ID | 0 | PASS |
| Date | 0 | PASS |
| Orders | 0 | PASS |
| Average price | 0 | PASS |
| Revenue | 0 | PASS |
| Marketing spend | 0 | PASS |

Aggregate control totals for orders, revenue and marketing spend
matched the deduplicated source data within the specified tolerance.

### Feature Engineering

| Validation | Errors | Result |
|---|---:|---|
| Log population | 0 | PASS |
| Price gap | 0 | PASS |
| Weekend indicator | 0 | PASS |
| Day index | 0 | PASS |
| Treatment indicator | 0 | PASS |

### Business Rules

No invalid values were detected in the following checks:

- Non-positive revenue
- Negative orders
- Non-positive average prices
- Non-positive competitor prices
- Negative marketing expenditure
- Non-positive population
- Infinite numerical values

## 12. Automated Test Execution

The existing test suite was executed using:

```bash
python -m pytest -v
```

| Test Case | Result |
|---|---|
| `test_panel_balanced_and_clean` | PASS |
| `test_single_treated_unit_and_timing` | PASS |
| `test_dag_is_acyclic_and_has_effect_edge` | PASS |
| `test_dowhy_identifies_backdoor` | PASS |
| `test_split_no_leakage_and_donor_pool` | PASS |
| `test_ground_truth_positive` | PASS |

### Regression Test Results

| Metric | Before Fix | After Fix |
|---|---:|---:|
| Tests executed | 6 | 6 |
| Tests passed | 6 | 6 |
| Tests failed | 0 | 0 |
| Pandas deprecation warnings | 2 | 0 |
| Execution time | 5.87s | 5.88s |

Additional warning-sensitive execution:

```bash
python -m pytest -q -W error::pandas.errors.Pandas4Warning
```

Result: 6 passed in 4.23 seconds.

The automated suite passed all six existing tests. The additional
data reconciliation and benchmark checks described above were
performed manually using Pandas and NumPy.

## 13. QA Observations and Resolutions

| ID | Observation | Priority | Status |
|---|---|---|---|
| QA-01 | Deprecated Pandas weekend properties | Low | Fixed on QA branch |
| QA-02 | DoWhy report differs from committed representation | Low | Open |
| QA-03 | Donor selection includes holdout observations | Medium | Open |
| QA-04 | Backward filling may use future prices on other datasets | Medium | Open |
| QA-05 | SciPy and Scikit-learn are indirect dependencies | Low | Open |

### Resolved Compatibility Issue

Updated deprecated `dayofweek` properties to `day_of_week` in:

- `src/data_generator.py`
- `src/ingest.py`

Commit: `903bf10`

Regression testing confirmed that all existing tests passed
without the previous Pandas deprecation warnings.

## 14. Scope and Limitations

This report covers the Week 1 data pipeline and existing test suite.

The following activities remain outside the completed validation scope:

- Synthetic Control optimization convergence
- Week 2 model performance acceptance
- Model fitting leakage prevention
- DML methodological validation
- Sensitivity analysis and cross-validation
- Dashboard and end-to-end pipeline integration

The absence of `revenue_counterfactual` from the inspected processed
panel and period datasets was verified. Direct model access to
privileged validation data requires separate testing.

## 15. Conclusion

The Week 1 pipeline passed the executed data quality, integrity,
reconciliation, temporal separation and benchmark verification checks.

No blocking defects were identified within the completed scope.

The verified baseline metrics can be used for subsequent Week 2
performance comparisons. Outstanding methodological observations
should be reviewed during further model development and testing.

**Prepared by:** Kushal Shah  
**Responsibility:** End-to-End Integration, Testing and QA