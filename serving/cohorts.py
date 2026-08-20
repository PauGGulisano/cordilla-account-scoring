"""Cohort construction: freshness first, then evidence pattern.

Two ideas from the audit drive everything here.

1. **The engagement features are windows, not states.** `web_touchpoints_90d`
   counts the 90 days *before that account's snapshot_date*. The scoring batch
   has a median snapshot age of 121 days and 42 accounts older than a year, so
   for a large slice of it that window closed months ago. "5 web touchpoints"
   on a 400-day-old snapshot does not mean the account is browsing the site
   now. The model cannot see this at all -- `snapshot_date` is not one of its
   inputs -- so the serving layer has to.

2. **Cohorts are built from evidence, not from the score.** Audit steps 5 and 6
   showed the model's ranking loses to a single column, so grouping by score
   band would be grouping by something that does not predict. The patterns below
   are defined on the signals that did hold up, and each one is a *hypothesis
   about why this account might be in market* -- something a rep can act on and,
   crucially, be wrong about in a visible way.
"""
from __future__ import annotations

import pandas as pd

# Freshness bands, in days between snapshot_date and 2026-08-01.
# 90 is the natural cut: past it, the account's entire activity window predates
# the last quarter and describes a state that may no longer exist.
FRESH_MAX = 90
AGING_MAX = 180

# Top-quartile web engagement in the scoring batch (75th pct = 5).
# On cold training accounts, conversion climbs 3.3% -> 5.9% -> 11.8% across
# 0 / 6-8 / 9+ touchpoints, so this is where the signal actually lives.
HIGH_WEB = 6
HIGH_INTENT = 40.0


def add_freshness(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["freshness"] = pd.cut(
        df.age_days,
        [-1, FRESH_MAX, AGING_MAX, 10**6],
        labels=["fresh", "aging", "expired"],
    ).astype(str)
    return df


def assign_cohort(row) -> str:
    """One account -> one cohort. Order matters; first match wins.

    Deliberately rule-based rather than clustered. A rep has to be able to hear
    the rule, disagree with it, and tell us it is wrong -- which is the feedback
    channel this whole thing needs and the previous effort never had.
    """
    if row.freshness == "expired":
        return "E0_stale_evidence"
    if row.trial_started == 1 and row.trial_active_users >= 1:
        return "A_active_evaluation"
    if row.trial_started == 1 and row.trial_active_users == 0:
        return "B_stalled_trial"
    if row.web_touchpoints_90d >= HIGH_WEB:
        return "C_self_directed_research"
    if pd.notna(row.intent_score) and row.intent_score >= HIGH_INTENT:
        return "D_vendor_intent_only"
    return "E1_thin_evidence"


# Cohorts a rep should spend the week on. E0 and E1 are deliberately excluded
# from calling -- see build_worklist.py, they get a different disposition.
CALLABLE_COHORTS = [
    "A_active_evaluation",
    "B_stalled_trial",
    "C_self_directed_research",
    "D_vendor_intent_only",
]

COHORT_LABELS = {
    "A_active_evaluation": "Active evaluation",
    "B_stalled_trial": "Stalled trial",
    "C_self_directed_research": "Self-directed research",
    "D_vendor_intent_only": "Vendor intent only",
    "E0_stale_evidence": "Evidence expired",
    "E1_thin_evidence": "No usable evidence",
}

# What each pattern is evidence OF. Passed to the LLM as grounding so it writes
# a hypothesis about the pattern rather than inventing account-level facts.
COHORT_EVIDENCE = {
    "A_active_evaluation":
        "Started a trial and has at least one active user. Product telemetry "
        "exists, which it does not for most accounts.",
    "B_stalled_trial":
        "Started a trial and has zero active users. Something got far enough to "
        "sign up and then stopped.",
    "C_self_directed_research":
        f"No trial, but {HIGH_WEB}+ web touchpoints in the window. On cold "
        f"training accounts this band converts at 5.9-11.8% against a 4.7% base "
        f"rate -- the strongest signal that survived the audit.",
    "D_vendor_intent_only":
        f"No trial, low web activity, but third-party intent score >= "
        f"{HIGH_INTENT}. Signal comes entirely from a vendor, with nothing "
        f"observed first-party to corroborate it.",
}


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = add_freshness(df)
    df["cohort"] = df.apply(assign_cohort, axis=1)
    df["cohort_label"] = df.cohort.map(COHORT_LABELS)
    return df


def cohort_profile(df: pd.DataFrame, cohort: str) -> dict:
    """Aggregate stats for one cohort.

    This dict is the ONLY thing about a cohort that reaches the LLM. No account
    rows, no account ids, no free text -- so the model cannot invent a fact
    about a specific company. See llm.py.
    """
    g = df[df.cohort == cohort]
    return {
        "cohort": cohort,
        "label": COHORT_LABELS[cohort],
        "n_accounts": int(len(g)),
        "evidence": COHORT_EVIDENCE.get(cohort, ""),
        "median_snapshot_age_days": int(g.age_days.median()),
        "pct_fresh": round((g.freshness == "fresh").mean() * 100, 1),
        "account_type_mix": g.account_type.value_counts().to_dict(),
        "top_industries": g.industry.value_counts().head(3).to_dict(),
        "median_employee_count": int(g.employee_count.median()),
        "median_web_touchpoints": float(g.web_touchpoints_90d.median()),
        "pct_with_intent_data": round(g.intent_score.notna().mean() * 100, 1),
        "median_intent_when_present": (
            round(float(g.intent_score.median()), 1) if g.intent_score.notna().any() else None
        ),
        "median_mql_90d": float(g.mql_count_90d.median()),
    }
