"""Shared loaders and constants for the audit scripts.

Every audit script imports from here so there is exactly one definition of
"today", one feature list, and one way to load the model. If any of those are
wrong, they are wrong everywhere at once and consistently, which is the point.
"""
import pickle
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

# The README is explicit: both CSVs are static snapshots generated as of this
# date. Every recency/age calculation in the audit anchors here, never on the
# system clock. This matters a lot -- see 02_label_maturity.py.
TODAY = pd.Timestamp("2026-08-01")

# Feature columns in the exact order the model was trained on (from the README,
# verified against the fitted ColumnTransformer in 00_model_anatomy.py and 01_data_integrity.py).
FEATURES = [
    "account_type",
    "employee_count",
    "industry",
    "intent_score",
    "mql_count_90d",
    "trial_started",
    "trial_active_users",
    "web_touchpoints_90d",
    "sales_contacts_90d",
]

TARGET = "converted_within_90d"

# The label is "converted within 90 days of the snapshot". An account whose
# snapshot is younger than this has not had the full window to convert yet.
LABEL_WINDOW_DAYS = 90


def load_training() -> pd.DataFrame:
    df = pd.read_csv(REPO / "data" / "training_data.csv", parse_dates=["snapshot_date"])
    df["age_days"] = (TODAY - df["snapshot_date"]).dt.days
    return df


def load_scoring() -> pd.DataFrame:
    df = pd.read_csv(REPO / "data" / "accounts_to_score.csv", parse_dates=["snapshot_date"])
    df["age_days"] = (TODAY - df["snapshot_date"]).dt.days
    return df


def load_model():
    with open(REPO / "model" / "model.pkl", "rb") as f:
        return pickle.load(f)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def finding(text: str) -> None:
    """Mark a conclusion, so the findings are greppable in the output."""
    print(f"\n  >> FINDING: {text}\n")
