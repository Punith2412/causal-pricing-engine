# Causal Inference & Synthetic Control Engine for Algorithmic Pricing

Zaalima Development - Data Analytics Enterprise Project 1.
Estimates the true causal revenue lift of a dynamic pricing change using Synthetic Control and Double Machine Learning.

## Team and ownership

| Week | Scope | Owner |
|---|---|---|
| 1 | Data ingestion, DAG, pre/post split | Week 1 lead (this commit history) |
| 2 | Synthetic control, DML, MSPE | Teammate 2 |
| 3 | ATE / CATE, sensitivity, cross-validation | Teammate 3 |
| 4 | Streamlit app, diagnostics, executive report | Teammate 4 |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_week1.py      # regenerates data, DAG, splits, figures
pytest -q                # 6 tests
```

## Week 1 status

- [x] Ingest transactions, competitor pricing telemetry, and market metadata (with validation and cleaning)
- [x] DAG built in DoWhy, confounders identified, backdoor set derived
- [x] Pre-treatment fit / holdout windows separated from the post period
- [x] Donor pool built (spillover neighbours excluded) and baseline benchmark computed
- [x] Handoff for Week 2: [docs/week1_handoff.md](docs/week1_handoff.md)

## Repo layout

```
src/config.py          constants shared by all weeks
src/data_generator.py  synthetic marketplace with a known true effect
src/ingest.py          load, validate, clean, merge, feature-engineer
src/dag.py             DoWhy causal model, identification, DAG figure
src/split.py           pre/post split, donor pool, naive benchmark
src/plots.py           baseline diagnostics
tests/                 pytest suite
reports/               DAG, estimand, data-quality report, figures
docs/                  handoff and notes
```

## Git workflow

- `main` is protected. Work on `week<N>/<topic>` branches and merge by pull request.
- Commit messages: `type(scope): summary` (`feat(ingest): add schema validation`).
- Push at least one commit every day.
