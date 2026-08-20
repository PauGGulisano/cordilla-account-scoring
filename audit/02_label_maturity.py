"""Audit step 2 -- can the label in this file even be true?

Step 1 found the conversion rate collapsing to 3.2% in 2026Q2. The obvious
explanation is a real change in the market. The less flattering explanation is
that the label is mechanically incapable of being 1 for recent rows.

The target is `converted_within_90d`: did this account convert within 90 days of
its snapshot. Both CSVs were generated as of 2026-08-01. So any row whose
snapshot is younger than 90 days has not yet had 90 days in which to convert.
Its label is not an observation. It is a row whose outcome is still pending,
written down as a zero.
"""
import numpy as np
import pandas as pd

from _common import FEATURES, LABEL_WINDOW_DAYS, TARGET, TODAY, finding, load_training, section

pd.set_option("display.width", 200)


def main() -> None:
    tr = load_training()
    tr["window_closed"] = tr.age_days >= LABEL_WINDOW_DAYS

    section("2.1  Is the 90-day window closed for every row?")
    summary = tr.groupby("window_closed").agg(n=(TARGET, "size"), conversions=(TARGET, "sum"),
                                              rate=(TARGET, "mean"))
    print(summary.round(4).to_string())

    immature = tr[~tr.window_closed]
    print(f"\nRows whose window has NOT closed: {len(immature)} ({len(immature) / len(tr):.1%} of the file)")
    print(f"Conversions recorded among them:  {int(immature[TARGET].sum())}")

    print("\nBroken out by how much of the window has actually elapsed:")
    bins = pd.cut(immature.age_days, [-1, 15, 30, 45, 60, 75, 89],
                  labels=["0-15d", "16-30d", "31-45d", "46-60d", "61-75d", "76-89d"])
    print(immature.groupby(bins, observed=True).agg(n=(TARGET, "size"), conversions=(TARGET, "sum")).to_string())

    finding(
        f"All {len(immature)} rows with an open window are labelled 0, and not one "
        f"of them is a 1. This is not a market signal. These are censored outcomes "
        f"recorded as negatives. The censoring is graded: a row 5 days old has had "
        f"5% of its window, a row 85 days old has had 94%."
    )

    section("2.2  How much does that distort the base rate?")
    mature = tr[tr.window_closed]
    observed = tr[TARGET].mean()
    mature_rate = mature[TARGET].mean()
    # If the censored rows eventually convert at the mature rate, this is roughly
    # how many true positives are currently sitting in the file as zeros.
    expected_missed = len(immature) * mature_rate
    print(f"Observed base rate over the whole file : {observed:.4f}  ({int(tr[TARGET].sum())} / {len(tr)})")
    print(f"Base rate on mature rows only          : {mature_rate:.4f}  ({int(mature[TARGET].sum())} / {len(mature)})")
    print(f"Relative understatement of the base rate: {(mature_rate - observed) / mature_rate:.1%}")
    print(f"\nExpected conversions hidden in the censored rows: ~{expected_missed:.1f}")
    print(f"  (vs {int(tr[TARGET].sum())} conversions actually recorded in the file)")

    section("2.3  Is the censoring random, or is it aimed at a segment?")
    # This is the question that decides whether the damage is dilution (harmless-ish)
    # or directional bias (poisons what the model learns).
    print("Share of rows that are censored, by segment:\n")
    for col in ["account_type", "industry"]:
        seg = tr.groupby(col).agg(n=("window_closed", "size"),
                                  censored=("window_closed", lambda s: (~s).sum()))
        seg["censored_pct"] = (seg.censored / seg.n * 100).round(1)
        print(seg.to_string(), "\n")

    print("Feature means, censored rows vs mature rows:\n")
    num = [f for f in FEATURES if f not in ("account_type", "industry")]
    cmp = pd.DataFrame({
        "mature": mature[num].mean(),
        "censored": immature[num].mean(),
    })
    cmp["ratio"] = (cmp.censored / cmp.mature).round(3)
    print(cmp.round(3).to_string())

    print("\nintent_score coverage:")
    print(f"  mature rows   : {mature.intent_score.notna().mean():.1%} covered")
    print(f"  censored rows : {immature.intent_score.notna().mean():.1%} covered")

    finding(
        "The censored rows are not a random 8% of the file, and the skew is "
        "specifically in MARKETING engagement: +33% MQLs and +11% web touchpoints "
        "versus mature rows, while sales_contacts_90d is 21% LOWER (they are new, "
        "so nobody has worked them yet). So the model is shown a block of accounts "
        "that look marketing-warm and sales-untouched, all labelled 'did not "
        "convert'. That is precisely the profile of the account a rep should be "
        "calling, and the file teaches the model to score it down. Note the "
        "direction is inferred from the feature skew, not measured on the fitted "
        "model -- step 4 tests whether it actually shows up in performance."
    )

    section("2.4  Connecting this to the folklore")
    print(
        "The brief mentions an earlier scoring effort that tested well and lost\n"
        "credibility a couple of quarters after launch. This mechanism reproduces\n"
        "that pattern exactly:\n\n"
        "  1. Train on a pooled file whose most recent slice has censored labels.\n"
        "  2. Evaluate with a random split. The censored rows land in train and\n"
        "     test alike, so the bias is present on both sides and cancels out.\n"
        "     The test metric looks fine.\n"
        "  3. Ship. In production every account is fresh, so production looks like\n"
        "     the censored slice -- the slice the model was taught to score low.\n"
        "  4. Reps see accounts that are obviously warm getting mediocre scores,\n"
        "     stop trusting it, and the effort dies without anyone writing up why.\n\n"
        "This is a hypothesis about the previous effort, not a proven history. But\n"
        "it is a mechanism that is present in THIS file, right now, and it is\n"
        "testable: step 4 measures whether a random split really does flatter the\n"
        "model relative to an out-of-time split."
    )

    print(f"\n[reference date used throughout: {TODAY.date()}]")


if __name__ == "__main__":
    main()
