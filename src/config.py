"""Single source of truth for Week 1 constants. Weeks 2-4 import from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

SEED = 42
N_MARKETS = 30
N_DAYS = 180
START_DATE = "2025-01-01"
TREAT_DAY = 120                 # day index (0-based) when dynamic pricing goes live
TREATED_MARKET = "M01"
NEIGHBOR_MARKETS = ["M02", "M03", "M04"]   # same region, exposed to spillover
TRUE_LIFT_WEEKDAY = 0.08        # log-revenue lift, weekdays
TRUE_LIFT_WEEKEND = 0.12        # log-revenue lift, weekends (heterogeneity for CATE)
RAMP_DAYS = 14                  # effect ramps in over two weeks
SPILLOVER_EFFECT = -0.02        # demand diversion from neighbours
COMPETITOR_STEP = 0.04          # competitor price hike at TREAT_DAY-5 (confounder)

FIT_FRACTION = 0.8              # share of pre-period used to fit synthetic control
MIN_PRE_CORR = 0.0              # donor eligibility floor (pre-period correlation)

TREATMENT_COL = "treated_post"
OUTCOME_COL = "revenue"
CONFOUNDERS = [
    "competitor_price",
    "marketing_spend",
    "log_population",
    "avg_income",
    "is_weekend",
    "day_index",
]
