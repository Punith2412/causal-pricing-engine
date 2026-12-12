# Week 1 → Week 2 Handoff

Owner: Week 1 lead. Consumers: Weeks 2–4 teammates.
Run everything with `python run_week1.py` (about 5 seconds, fully reproducible, seed 42).

## What you get

| File | Use |
|---|---|
| `data/processed/panel.csv` | Clean balanced panel, 30 markets × 180 days. Start here. |
| `data/processed/pre_period.csv` | Days 0–119. Column `window` = `fit` (days 0–95) or `holdout` (96–119). |
| `data/processed/post_period.csv` | Days 120–179 (treatment period). |
| `data/processed/revenue_wide.csv` | Date × market revenue matrix, ready for the synthetic control optimizer. |
| `data/processed/split_info.json` | Treated unit, T0, donor pool, exclusions, benchmarks to beat. |
| `reports/identified_estimand.txt` | DoWhy identification output (backdoor adjustment set). |
| `reports/dag_assumptions.md` + `figures/dag.png` | DAG with a reason for every edge. |
| `data/raw/ground_truth.json` | True ATT. **Validation only.** |

## Key facts

- Treated market: `M01`. Launch: day index 120 (2025-05-01).
- Treatment column: `treated_post` (1 only for M01 on or after day 120). Outcome: `revenue`.
- Confounders: `competitor_price`, `marketing_spend`, `log_population`, `avg_income`, `is_weekend`, `day_index`.
- DoWhy backdoor adjustment set: `competitor_price`, `day_index`, `log_population`.
- Donor pool: 26 markets. `M02`–`M04` are excluded (same-region spillover).
- Effect ramps in over 14 days. Weekend lift is larger than weekday lift, so CATE has signal.

## Week 2 targets

- Synthetic control: weights over the donor pool, fit on days 0–95, validate on the holdout days 96–119.
- Beat the naive benchmark in `split_info.json` (`benchmarks_to_beat`).
- DML: use the Week 1 confounder list. Do not add post-treatment variables.

## Rules

1. Never use `revenue_counterfactual` or `ground_truth.json` in fitting. They exist only to check your final ATT/CATE.
2. Import constants from `src/config.py`. Do not hardcode T0 or market IDs.
3. Do not edit `data/raw` outputs by hand. Change `src/data_generator.py` and rerun.

## Swapping in real data

Replace the three files in `data/raw/` (same columns, see `REQUIRED` in `src/ingest.py`) and update `src/config.py`. The rest of the pipeline is unchanged.
