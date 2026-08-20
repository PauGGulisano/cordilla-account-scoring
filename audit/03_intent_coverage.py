"""Audit step 3 -- the 40% of rows with no intent data, and what the pipeline does to them.

`intent_score` is missing on ~40% of rows in both files. The brief frames this as
partial third-party vendor coverage, which is realistic. The question an audit
has to ask is not "is there missing data" (obviously) but: **is the missingness
informative, and does the pipeline destroy that information?**

The pipeline imputes with `SimpleImputer(strategy="median")`. That is a decision
with consequences, and nobody documented it.
"""
import numpy as np
import pandas as pd

from _common import FEATURES, TARGET, finding, load_model, load_training, section

pd.set_option("display.width", 200)


def main() -> None:
    tr = load_training()
    model = load_model()
    tr["intent_missing"] = tr.intent_score.isna()
    tr["pred"] = model.predict_proba(tr[FEATURES])[:, 1]

    section("3.1  Is missing intent informative about the outcome?")
    g = tr.groupby("intent_missing").agg(n=(TARGET, "size"), conversions=(TARGET, "sum"),
                                         conv_rate=(TARGET, "mean"))
    print(g.round(4).to_string())
    covered = tr[~tr.intent_missing][TARGET].mean()
    absent = tr[tr.intent_missing][TARGET].mean()
    print(f"\nCovered accounts convert at {covered:.2%}, uncovered at {absent:.2%}"
          f"  -->  {covered / absent:.2f}x")
    finding(
        f"Whether the intent vendor has ANY data on an account is itself a strong "
        f"predictor: {covered:.1%} vs {absent:.1%} conversion, a {covered / absent:.1f}x gap. "
        f"The presence of the signal carries information independent of its value."
    )

    section("3.2  Where does the coverage gap actually come from?")
    # The brief says intent data skews toward larger accounts. Worth checking
    # rather than repeating -- the naive median comparison says almost nothing.
    print("Median employee_count by coverage:")
    print(tr.groupby("intent_missing").employee_count.median().to_string())
    print("\nCoverage rate by employee_count decile:")
    tr["emp_decile"] = pd.qcut(tr.employee_count, 10, labels=False, duplicates="drop")
    cov = tr.groupby("emp_decile").agg(
        n=("intent_missing", "size"),
        emp_lo=("employee_count", "min"),
        emp_hi=("employee_count", "max"),
        covered_pct=("intent_missing", lambda s: (~s).mean() * 100),
        conv_rate=(TARGET, "mean"),
    )
    print(cov.round(3).to_string())
    finding(
        "Coverage is essentially FLAT across the size distribution in this file. "
        "The brief's stated 'intent data skews toward larger accounts' does not "
        "reproduce here, so the coverage gap is not a size proxy -- it behaves "
        "closer to missing-at-random on size while still predicting the outcome. "
        "Worth naming as a discrepancy between the documented data-generating "
        "story and the file I was handed."
    )

    section("3.3  What the median imputer does to those rows")
    med = tr.intent_score.median()
    print(f"Median intent_score used for imputation: {med:.1f}")
    print(f"That is the {(tr.intent_score.dropna() < med).mean():.0%}th percentile of observed intent.\n")
    print("So every uncovered account is presented to the model as a perfectly")
    print("average-intent account. Not as unknown -- as average.\n")

    print("Model's mean predicted probability vs actual, by coverage:")
    cal = tr.groupby("intent_missing").agg(n=("pred", "size"), mean_pred=("pred", "mean"),
                                           actual=(TARGET, "mean"))
    cal["pred_over_actual"] = (cal.mean_pred / cal.actual).round(2)
    print(cal.round(4).to_string())

    over = cal.loc[True, "mean_pred"] / cal.loc[True, "actual"]
    under = cal.loc[False, "mean_pred"] / cal.loc[False, "actual"]
    finding(
        f"The imputation choice produces a systematic, directional error. Accounts "
        f"with no intent coverage are scored {over:.2f}x their true conversion rate "
        f"(over-scored), while covered accounts are scored {under:.2f}x theirs "
        f"(under-scored). Roughly 40% of any batch is over-scored and 60% "
        f"under-scored, purely as a function of which accounts a third-party "
        f"vendor happens to cover. Nothing about the account changed."
    )

    section("3.4  What this costs at the top of the list")
    # This is the part that matters operationally: who ends up in the worked set.
    top = tr.nlargest(120, "pred")  # top decile, the only band step 5 finds usable
    print(f"Top 120 scored accounts (top decile):")
    print(f"  share with no intent coverage : {top.intent_missing.mean():.1%}")
    print(f"  vs base rate in the file      : {tr.intent_missing.mean():.1%}")
    print(f"\n  conversion within the top decile, split by coverage:")
    print(top.groupby("intent_missing").agg(n=(TARGET, "size"), conv=(TARGET, "mean")).round(4).to_string())

    finding(
        "Important qualifier that cuts against my own 3.3 finding: the top decile "
        "is only 10.8% uncovered against a 40.2% file-wide rate. A high score "
        "mostly requires a high observed intent value, and only covered accounts "
        "can have one -- so the imputation bias does NOT contaminate the top of "
        "the list much. It lives in the middle band, inflating uncovered accounts "
        "from 'unknown' to 'mediocre'. That reinforces the same conclusion as "
        "step 5: the top decile is the trustworthy part, the middle is noise "
        "with a vendor-coverage artefact baked into it."
    )

    section("3.5  Would fixing it be cheap?")
    print(
        "Yes, and that is worth saying plainly in the proposal: adding a single\n"
        "binary `intent_covered` feature alongside the imputed value lets the model\n"
        "separate 'average intent' from 'no data'. It is a one-line change to the\n"
        "ColumnTransformer (SimpleImputer(add_indicator=True)).\n\n"
        "I am NOT making that change -- the brief is explicit that auditing, not\n"
        "rebuilding, is the job. But it belongs in the writeup as the single\n"
        "highest-leverage fix, because it tells whoever owns v2 where to start."
    )


if __name__ == "__main__":
    main()
