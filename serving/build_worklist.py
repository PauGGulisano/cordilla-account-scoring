"""Build one week of outbound for an SDR manager, as a measurable experiment.

    python serving/build_worklist.py [--capacity 60] [--show-prompt]

WHAT THIS PRODUCES, AND WHY IT IS SHAPED THIS WAY
--------------------------------------------------
Not a per-account brief and not a priority tier. Both are ruled out by the
brief, and the audit rules them out independently: a tier needs a ranking you
trust, and step 6 found the model at chance on cold accounts.

What it produces instead is **a week of work with a measurement attached**. The
unit is a cohort, not an account. Each cohort carries one hypothesis about why
those accounts might be in market, one opening that follows from it, and one
disqualifier that lets a rep kill it fast. The batch is split into a champion
arm, a challenger arm and an untouched holdout, so that in 90 days there is a
number instead of folklore.

That last part is the actual point. The previous scoring effort at Cordilla
"quietly lost credibility" because nobody could say whether it worked. The
expensive failure was not a bad model, it was an unmeasurable one. So the
measurement is not a reporting layer bolted on afterwards -- it is the
deliverable, and the worklist is what makes it possible to collect.

THE MODEL'S ROLE HERE
---------------------
It runs, on every account, exactly as the brief asks. It just does not get to
drive the worklist, because it did not earn that. It drives the *challenger*
arm, against a champion arm ranked by the one column the audit showed actually
works on cold accounts. If the model beats it over enough weeks, it graduates.
If it does not, we will know that too, which is more than anyone can say today.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohorts as ch
import llm

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "output"
TODAY = pd.Timestamp("2026-08-01")

FEATURES = ["account_type", "employee_count", "industry", "intent_score",
            "mql_count_90d", "trial_started", "trial_active_users",
            "web_touchpoints_90d", "sales_contacts_90d"]

HOLDOUT_FRAC = 0.15
SEED = 20260801

# The champion ranker. Not a model: the single column that beat everything else
# on cold accounts in audit step 6 (2.83x base rate at the top decile, bootstrap
# CI [1.05, 4.71]). intent_score breaks ties because it was the runner-up.
CHAMPION_SORT = ["web_touchpoints_90d", "intent_score"]


def load_batch() -> pd.DataFrame:
    df = pd.read_csv(REPO / "data" / "accounts_to_score.csv", parse_dates=["snapshot_date"])
    df["age_days"] = (TODAY - df.snapshot_date).dt.days
    return df


def score(df: pd.DataFrame) -> pd.DataFrame:
    with open(REPO / "model" / "model.pkl", "rb") as f:
        model = pickle.load(f)
    df = df.copy()
    df["model_score"] = model.predict_proba(df[FEATURES])[:, 1]
    return df


def assign_arms(df: pd.DataFrame, capacity: int) -> pd.DataFrame:
    """Randomise eligible accounts into holdout / champion / challenger.

    Randomising the POOLS and then ranking within each one keeps the arms
    disjoint and comparable. Ranking first and splitting afterwards would put
    the same accounts in both arms and there would be nothing to compare.
    """
    df = df.copy()
    df["arm"] = "not_worked"
    df["rank_in_arm"] = np.nan

    eligible = df.cohort.isin(ch.CALLABLE_COHORTS)
    idx = df.index[eligible].to_numpy()
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)

    n_hold = int(round(len(idx) * HOLDOUT_FRAC))
    holdout, rest = idx[:n_hold], idx[n_hold:]
    champ_pool, chall_pool = rest[: len(rest) // 2], rest[len(rest) // 2:]

    df.loc[holdout, "arm"] = "holdout"

    per_arm = max(1, capacity // 2)
    champ = (df.loc[champ_pool]
               .sort_values(CHAMPION_SORT, ascending=False, na_position="last")
               .head(per_arm).index)
    chall = df.loc[chall_pool].sort_values("model_score", ascending=False).head(per_arm).index

    df.loc[champ, "arm"] = "champion_web_touchpoints"
    df.loc[champ, "rank_in_arm"] = range(1, len(champ) + 1)
    df.loc[chall, "arm"] = "challenger_model"
    df.loc[chall, "rank_in_arm"] = range(1, len(chall) + 1)

    # Everything left in a pool but below the capacity cut.
    df.loc[[i for i in rest if df.at[i, "arm"] == "not_worked"], "arm"] = "eligible_not_reached"
    return df


def required_sample(p_control: float, lift: float, alpha=0.05, power=0.80) -> int:
    """Accounts per arm needed to detect `lift` over `p_control`.

    Included because the honest answer to "will one week settle this?" is no,
    and it is better to say that up front than to over-read week one.
    """
    from math import sqrt
    from statistics import NormalDist
    nd = NormalDist()
    p1, p2 = p_control, p_control * lift
    pbar = (p1 + p2) / 2
    z_a, z_b = nd.inv_cdf(1 - alpha / 2), nd.inv_cdf(power)
    num = (z_a * sqrt(2 * pbar * (1 - pbar)) + z_b * sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p2 - p1) ** 2))


def digest(df: pd.DataFrame, plays: dict, capacity: int) -> str:
    L: list[str] = []
    a = L.append
    a(f"# Outbound worklist — week of {TODAY.date()}\n")
    a(f"Batch: {len(df)} accounts scored. Capacity assumed: {capacity} calls.\n")

    a("## Before anything else: how much of this batch is actually current\n")
    fr = df.freshness.value_counts().reindex(["fresh", "aging", "expired"]).fillna(0).astype(int)
    a("| snapshot age | accounts | what the activity counts describe |")
    a("|---|---|---|")
    a(f"| under 90 days (fresh) | {fr['fresh']} | a window overlapping now |")
    a(f"| 91–180 days (aging) | {fr['aging']} | last quarter, probably still directional |")
    a(f"| over 180 days (expired) | {fr['expired']} | a window that closed months ago |")
    a("")
    a(f"**{fr['expired']} of {len(df)} accounts ({fr['expired'] / len(df):.0%}) carry evidence that has "
      f"expired.** Their `*_90d` counts are measured against a snapshot that is "
      f"now {df[df.freshness == 'expired'].age_days.median():.0f} days old at the median. "
      f"The model scores them anyway — `snapshot_date` is not one of its inputs, "
      f"so it cannot tell them apart from fresh ones. They are routed to "
      f"re-verification below, not to a rep.\n")

    a("## The week\n")
    for c in ch.CALLABLE_COHORTS:
        g = df[df.cohort == c]
        if g.empty:
            continue
        p = plays[c]
        worked = g[g.arm.isin(["champion_web_touchpoints", "challenger_model"])]
        a(f"### {ch.COHORT_LABELS[c]} — {len(g)} accounts, {len(worked)} on this week's list")
        a(f"*Confidence: **{p['confidence']}*** · evidence: {ch.COHORT_EVIDENCE[c]}\n")
        a(f"- **Why they might be in market.** {p['hypothesis']}")
        a(f"- **Open on.** {p['opening_angle']}")
        a(f"- **Drop it if.** {p['disqualify_if']}")
        a(f"- **What this does not tell you.** {p['caveat']}")
        a(f"- Median snapshot age {g.age_days.median():.0f}d · "
          f"{(g.freshness == 'fresh').mean():.0%} fresh · "
          f"{g.intent_score.notna().mean():.0%} with intent coverage\n")

    a("## Not called this week, and why\n")
    for c in ["E0_stale_evidence", "E1_thin_evidence"]:
        g = df[df.cohort == c]
        if g.empty:
            continue
        a(f"- **{ch.COHORT_LABELS[c]}** — {len(g)} accounts. "
          + ("Snapshot older than 180 days: the evidence describes a state that "
             "may not exist. These are a data problem, not a calling problem — "
             "they go back to enrichment for a refreshed pull before anyone "
             "spends a dial on them."
             if c == "E0_stale_evidence" else
             "No trial, low web activity, no strong vendor intent. There is "
             "nothing here to build a call around. Calling them anyway is how "
             "reps learn to ignore the list."))
    a("")

    a("## The measurement\n")
    arms = df[df.arm.isin(["champion_web_touchpoints", "challenger_model", "holdout"])]
    a("| arm | accounts | worked? | ranked by |")
    a("|---|---|---|---|")
    for arm, label, ranked in [
        ("champion_web_touchpoints", "yes", "`web_touchpoints_90d` (audit step 6 winner)"),
        ("challenger_model", "yes", "`model.pkl` predicted probability"),
        ("holdout", "**no**", "random from the same eligible pool"),
    ]:
        a(f"| `{arm}` | {(df.arm == arm).sum()} | {label} | {ranked} |")
    a("")
    a("In 90 days, compare conversion across the three arms. Champion vs "
      "challenger answers *is the model worth anything?* Both vs holdout answers "
      "the question nobody asked last time: *is any of this beating leaving the "
      "accounts alone?*\n")

    n_arm = int((df.arm == "champion_web_touchpoints").sum())
    need = required_sample(0.047, 1.7)
    a(f"**Do not over-read week one.** At {n_arm} accounts per arm and a ~4.7% "
      f"base rate, each arm expects {0.047 * n_arm:.1f} conversions. Detecting a "
      f"1.7x difference at 80% power needs ~{need:,} accounts per arm, so this "
      f"design takes roughly {int(np.ceil(need / max(n_arm, 1)))} weeks of "
      f"accumulation to resolve. That is not a flaw in the design, it is the size "
      f"of the question. Anyone who claims a verdict in week three is doing what "
      f"was done last time.\n")

    a("## Where the model landed\n")
    m = df.model_score
    a(f"Scored all {len(df)} accounts, range {m.min():.3f}–{m.max():.3f} "
      f"(median {m.median():.3f}). Overlap between the two arms' top picks is "
      f"reported in `experiment_arms.csv`.\n")
    a("The scores are deliberately not shown to reps. Audit step 5 found them "
      "miscalibrated and step 6 found them at chance on cold accounts; a number "
      "on a screen gets trusted regardless of a footnote saying not to. The model "
      "earns its way onto the screen by winning the challenger arm, or it does "
      "not go on the screen.\n")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", type=int, default=60, help="calls available this week")
    ap.add_argument("--show-prompt", action="store_true", help="print the LLM prompt and exit")
    args = ap.parse_args()

    df = ch.build(score(load_batch()))

    if args.show_prompt:
        print(llm.preview_prompt(ch.cohort_profile(df, "C_self_directed_research")))
        return

    print(f"Scored {len(df)} accounts. Cohorts:")
    print(df.cohort_label.value_counts().to_string(), "\n")

    plays = {}
    for c in ch.CALLABLE_COHORTS:
        if (df.cohort == c).any():
            profile = ch.cohort_profile(df, c)
            plays[c] = llm.write_cohort_play(profile)
            print(f"  [{plays[c]['_source']}] play written for {ch.COHORT_LABELS[c]}")

    df = assign_arms(df, args.capacity)

    OUT.mkdir(exist_ok=True)
    (OUT / "digest.md").write_text(digest(df, plays, args.capacity), encoding="utf-8")
    cols = ["account_id", "account_type", "industry", "cohort_label", "freshness",
            "age_days", "arm", "rank_in_arm", "web_touchpoints_90d", "intent_score",
            "trial_active_users", "model_score"]
    df.sort_values(["arm", "rank_in_arm"])[cols].to_csv(OUT / "experiment_arms.csv", index=False)
    (OUT / "cohort_plays.json").write_text(json.dumps(plays, indent=2), encoding="utf-8")

    print(f"\nwrote {OUT / 'digest.md'}")
    print(f"wrote {OUT / 'experiment_arms.csv'}")
    print(f"wrote {OUT / 'cohort_plays.json'}")
    print("\n" + df.arm.value_counts().to_string())


if __name__ == "__main__":
    main()
