"""Audit step 1 -- what is this thing, and is the data underneath it sane?

Before asking whether the model is any good, establish what it actually is and
whether the file it was trained on holds together. Cheap checks, run first,
because if something here is broken nothing downstream is worth reading.
"""
import pandas as pd

from _common import FEATURES, TARGET, TODAY, finding, load_model, load_scoring, load_training, section

pd.set_option("display.width", 200)


def main() -> None:
    model = load_model()
    tr = load_training()
    sc = load_scoring()

    section("1.1  What the pipeline actually is")
    print(model)
    pre = model.named_steps["pre"]
    print("\nColumn groups the ColumnTransformer was fitted on:")
    for name, _, cols in pre.transformers_:
        print(f"  {name:10s} -> {cols}")

    # Confirm the README's stated feature order matches the fitted object rather
    # than trusting the prose.
    fitted_cols = [c for _, _, cols in pre.transformers_ if isinstance(cols, list) for c in cols]
    print(f"\nREADME feature list matches fitted columns (as a set): {set(fitted_cols) == set(FEATURES)}")
    print(f"snapshot_date used as a model input: {'snapshot_date' in fitted_cols}")
    finding(
        "snapshot_date is NOT a model input. The model has no notion of how old "
        "an account's data is, so a 2024 snapshot and a 2026 snapshot are scored "
        "identically. Recency is invisible to it."
    )

    section("1.2  Shapes, keys, overlap")
    print(f"training rows: {len(tr)}   scoring rows: {len(sc)}")
    print(f"duplicate account_id in training: {tr.account_id.duplicated().sum()}")
    print(f"duplicate account_id in scoring:  {sc.account_id.duplicated().sum()}")
    print(f"fully duplicated feature rows in training: {tr[FEATURES].duplicated().sum()}")
    overlap = set(tr.account_id) & set(sc.account_id)
    print(f"account_id overlap train/score: {len(overlap)}")
    print("  (no overlap means the scoring batch is genuinely unseen accounts,")
    print("   so at least we are not scoring rows the model memorised)")

    section("1.3  Missingness")
    miss = pd.DataFrame({
        "train_missing": tr[FEATURES].isna().sum(),
        "train_pct": (tr[FEATURES].isna().mean() * 100).round(1),
        "score_missing": sc[FEATURES].isna().sum(),
        "score_pct": (sc[FEATURES].isna().mean() * 100).round(1),
    })
    print(miss)

    section("1.4  Value ranges -- anything impossible?")
    num = ["employee_count", "intent_score", "mql_count_90d", "trial_started",
           "trial_active_users", "web_touchpoints_90d", "sales_contacts_90d"]
    print(tr[num].describe().T.round(2))
    print("\nNegative values anywhere:", (tr[num] < 0).any().any())

    # trial_active_users should be structurally impossible without a trial.
    orphan = tr[(tr.trial_started == 0) & (tr.trial_active_users > 0)]
    print(f"\nRows with trial_active_users > 0 but trial_started == 0: {len(orphan)}")
    print("  (this is the obvious internal-consistency trap; it is clean here)")

    section("1.5  Categoricals")
    for col in ["account_type", "industry"]:
        tr_vals, sc_vals = set(tr[col].unique()), set(sc[col].unique())
        print(f"\n{col}: {len(tr_vals)} levels in train, {len(sc_vals)} in score")
        print(f"  unseen in training (OneHotEncoder would zero these out): {sc_vals - tr_vals or 'none'}")
        print(tr[col].value_counts().to_string())

    section("1.6  Time span")
    for name, df in [("training", tr), ("scoring", sc)]:
        print(f"{name:9s} snapshot_date  {df.snapshot_date.min().date()} .. {df.snapshot_date.max().date()}"
              f"   (age in days vs TODAY={TODAY.date()}: {df.age_days.min()} .. {df.age_days.max()})")
    print("\nTraining rows per quarter, with conversion rate:")
    by_q = tr.groupby(tr.snapshot_date.dt.to_period("Q")).agg(n=(TARGET, "size"), conv_rate=(TARGET, "mean"))
    print(by_q.round(4).to_string())
    finding(
        "The training file spans nearly two years and the per-quarter conversion "
        "rate is not stable (4.0% in 2024Q4, 8.0% in 2025Q3, 3.2% in 2026Q2). "
        "A model trained on the pooled file learns an average of regimes that no "
        "longer exists. The 2026Q2 collapse is investigated in step 2."
    )


if __name__ == "__main__":
    main()
