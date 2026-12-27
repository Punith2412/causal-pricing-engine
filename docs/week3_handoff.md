# Week 3 - Quantify, stress-test, validate

Run: `python run_week1.py && python run_week3.py` (about 3 minutes). Tests: `pytest tests/test_week3.py -q`.
Week 3 is self-contained: it has its own synthetic-control and DML code in `src/week3/core.py` and needs only the Week 1 outputs.

## Task map (from the project document)

| Required task | Where |
|---|---|
| ATE and CATE | `src/week3/effects.py`, `reports/week3/ate.json`, `ate_cate_table.csv` |
| Sensitivity analysis against violated assumptions | `src/week3/sensitivity.py`, `reports/week3/sensitivity.json` |
| Cross-validation of the causal models | `src/week3/cross_validation.py`, `reports/week3/cross_validation.json` |

## Results (seed 42)

| Estimator | Lift % |
|---|---|
| Truth (simulation) | 8.59 |
| Naive pre/post | 7.84 |
| Synthetic control, raw | 12.37 |
| Synthetic control, adjusted | 10.12 (95% simulation band 5.1 to 15.2) |
| Double ML | 10.58 |

- Raw synthetic control is biased upward because competitors raised prices in the treated region just before launch. Adjusting for competitor price and marketing removes it (Monte Carlo mean error +5.70 pp raw, -0.07 pp adjusted).
- Both adjusted estimators sit about 1.5 to 2 pp above truth on this dataset. Across 20 simulated marketplaces the adjusted estimator has a standard deviation of 2.6 pp, so this is ordinary single-market noise, not bias.
- Reliable CATE cells (full effect, after the 14-day ramp): weekday 8.1% (truth 8.3), weekend 12.4% (truth 12.8). The 14-day ramp cells are noisy (sd about 4.4 pp): directional only.
- Placebo-in-space p = 0.037. The unobserved-confounder robustness value is 17%.
- Net effect including the same-region neighbours' lost demand is positive.

## Checks: 11 of 13 pass
The two failures are rolling-origin forecast-bias checks. The treated market's own noise made its pre-period forecasts about as noisy as the noisiest donors (z = -1.0 on signed bias, 92nd percentile on absolute bias). They are reported as FAIL on purpose. The full explanation, and the note that two checks were rewritten after the first run, are in `reports/week3/week3_report.md`.

## Contract for Week 4
Read, do not recompute:
- `reports/week3/ate.json`: headline ATE, bands, spillover, net effect, elasticities
- `reports/week3/ate_cate_table.csv`: columns `group`, `sc_adj_pct`, `dml_pct`, `truth_pct`
- `reports/week3/placebo_in_space.csv` and `figures/*.png` for the dashboard and report
Use the full-effect cells (`full_weekday`, `full_weekend`) for pricing recommendations.

## Rules
1. `truth_pct` columns and `data/raw/ground_truth*.csv|json` are for validation only. Never use them to fit anything.
2. Never quote a single point estimate without its band. One treated market means about +/-5 pp.
3. If Week 2's estimates differ from these by more than 2 pp, find out why before Week 4 uses either.
4. Thresholds for the pass/fail checks live in `run_week3.py`. Do not change them to get a pass.
