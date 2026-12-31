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
## Dashboard and Local Setup

### Prerequisites
- Python 3.10 or a compatible version supported by the project dependencies
- Git

### Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/Punith2412/causal-pricing-engine.git
cd causal-pricing-engine
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

### Run the Streamlit Dashboard

Start the dashboard from the project root:

```bash
python -m streamlit run app/app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser to explore the dashboard.

### Run the Tests

Run the automated test suite:

```bash
python -m pytest -q
```

The latest recorded test result is **25 passed**. Run the tests again after making changes to confirm the current result.

### Analytical Results and Validation

The project compares multiple causal estimation approaches, including Synthetic Control and Double Machine Learning (DML).

Previously recorded estimates include:

| Method | Estimated effect |
|---|---:|
| Naive pre/post comparison | 7.84% |
| Raw Synthetic Control | 12.37% |
| Adjusted Synthetic Control | 10.12% |
| Double Machine Learning | 10.58% |
| Simulated true effect | 8.59% |

These estimates come from the project's simulated data and should not be interpreted as verified real-world pricing effects.

Robustness checks include placebo analyses, leave-one-donor-out analysis, alternative model specifications, and rolling-origin validation.

**Known analytical limitations:** Two rolling-origin validation checks have previously failed: the absolute signed-bias threshold and the requirement that rolling-origin bias remain within the donor 90th-percentile benchmark. These results indicate that further validation and investigation are needed. They are analytical validation findings, distinct from automated software test results.

### Deployment

The dashboard is intended for deployment on Streamlit Community Cloud, connected to the project's GitHub repository. Public deployment is pending confirmation.

Before deployment, verify dependency compatibility, configure any required secrets securely, and confirm that the deployed application can access all required project files and data.
