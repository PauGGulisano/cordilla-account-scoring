"""Audit step 4 -- does a random split flatter this model? (the folklore, tested)

Step 2 proposed a mechanism for the earlier effort's quiet death: train on a
pooled file with censored recent labels, validate with a random split, and the
bias cancels across train and test so the metric looks fine. Production then
looks like the censored slice and the model disappoints.

That is a hypothesis. This script tests it.

METHODOLOGICAL NOTE, stated up front because it matters:
The brief says do not retrain the model, and I have not. `model/model.pkl` is
untouched and every other audit script scores with it as-is. What this script
does is fit **spec-identical clones** (`sklearn.base.clone`, so the same
hyperparameters and the same preprocessing, nothing tuned) purely to measure the
gap between two evaluation protocols. That gap is not a property of any single
fitted object, it can only be measured by refitting. The shipped model's own
in-sample number is reported alongside as the ceiling.

Sample sizes are small (1,200 rows, ~78 positives), so every number here is
reported with spread across repeats rather than as a point estimate.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from _common import FEATURES, LABEL_WINDOW_DAYS, TARGET, finding, load_model, load_training, section

pd.set_option("display.width", 200)
RNG = np.random.default_rng(0)
TOP_FRAC = 0.10


def precision_at_top(y_true, scores, frac=TOP_FRAC):
    """Conversion rate inside the top `frac` of the score ranking.

    This is the metric that maps to the actual decision -- a rep works the top
    of a list, not the whole ranking -- so it matters more than AUC here.
    """
    k = max(1, int(round(len(scores) * frac)))
    idx = np.argsort(scores)[::-1][:k]
    return float(np.mean(np.asarray(y_true)[idx])), k


def evaluate(spec, tr_df, te_df):
    m = clone(spec)
    m.fit(tr_df[FEATURES], tr_df[TARGET])
    p = m.predict_proba(te_df[FEATURES])[:, 1]
    y = te_df[TARGET].values
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, np.nan, int(y.sum())
    auc = roc_auc_score(y, p)
    prec, _ = precision_at_top(y, p)
    return auc, prec, int(y.sum())


def main() -> None:
    tr = load_training()
    shipped = load_model()
    spec = clone(shipped)  # same hyperparameters, unfitted

    tr["censored"] = tr.age_days < LABEL_WINDOW_DAYS
    base_rate = tr[TARGET].mean()

    section("4.0  The shipped model's own number, for reference")
    p_in = shipped.predict_proba(tr[FEATURES])[:, 1]
    auc_in = roc_auc_score(tr[TARGET], p_in)
    prec_in, k = precision_at_top(tr[TARGET], p_in)
    print(f"In-sample AUC of model.pkl on all 1,200 training rows : {auc_in:.4f}")
    print(f"In-sample precision @ top {TOP_FRAC:.0%} (n={k})              : {prec_in:.4f}"
          f"   ({prec_in / base_rate:.2f}x base rate of {base_rate:.4f})")
    finding(
        "This is an IN-SAMPLE number. The model was fit on these exact rows, so "
        "0.759 is a ceiling, not a performance estimate. There is no held-out set "
        "shipped with this model and no record of how it was validated -- which is "
        "an audit finding in its own right. Nobody at Cordilla can currently state "
        "this model's honest performance."
    )

    section("4.1  Protocol A -- random 70/30 split, 25 repeats")
    rows = []
    for seed in range(25):
        shuffled = tr.sample(frac=1.0, random_state=seed)
        cut = int(len(shuffled) * 0.7)
        auc, prec, npos = evaluate(spec, shuffled.iloc[:cut], shuffled.iloc[cut:])
        rows.append({"seed": seed, "auc": auc, "prec_top10": prec, "test_pos": npos})
    A = pd.DataFrame(rows)
    print(f"AUC              mean {A.auc.mean():.4f}   sd {A.auc.std():.4f}   "
          f"[{A.auc.min():.3f}, {A.auc.max():.3f}]")
    print(f"precision@top10% mean {A.prec_top10.mean():.4f}   sd {A.prec_top10.std():.4f}"
          f"   ({A.prec_top10.mean() / base_rate:.2f}x base)")
    print(f"positives in test set: median {A.test_pos.median():.0f}")

    section("4.2  Protocol B -- rolling-origin (out-of-time) split")
    print("Train on everything before a cut date, test on the quarter after it.")
    print("This is what an honest pre-launch validation would have looked like.\n")
    cuts = ["2025-07-01", "2025-10-01", "2026-01-01", "2026-04-01"]
    rows = []
    tr_sorted = tr.sort_values("snapshot_date")
    for cut in cuts:
        cut_ts = pd.Timestamp(cut)
        train = tr_sorted[tr_sorted.snapshot_date < cut_ts]
        test = tr_sorted[(tr_sorted.snapshot_date >= cut_ts) &
                         (tr_sorted.snapshot_date < cut_ts + pd.DateOffset(months=3))]
        if len(test) < 50:
            continue
        auc, prec, npos = evaluate(spec, train, test)
        rows.append({"cut": cut, "n_train": len(train), "n_test": len(test),
                     "test_pos": npos, "auc": auc, "prec_top10": prec,
                     "test_censored": int(test.censored.sum())})
    B = pd.DataFrame(rows)
    print(B.round(4).to_string(index=False))
    print(f"\nAUC mean across folds: {B.auc.mean():.4f}   sd {B.auc.std():.4f}")
    print(f"precision@top10% mean: {B.prec_top10.mean():.4f}   ({B.prec_top10.mean() / base_rate:.2f}x base)")

    section("4.3  Protocol C -- same rolling-origin, censored rows dropped from test")
    print("Isolates how much of any gap is the censoring artefact rather than")
    print("genuine drift. Same folds, but test rows whose 90-day window had not")
    print("closed by 2026-08-01 are excluded from scoring.\n")
    rows = []
    for cut in cuts:
        cut_ts = pd.Timestamp(cut)
        train = tr_sorted[tr_sorted.snapshot_date < cut_ts]
        test = tr_sorted[(tr_sorted.snapshot_date >= cut_ts) &
                         (tr_sorted.snapshot_date < cut_ts + pd.DateOffset(months=3)) &
                         (~tr_sorted.censored)]
        if len(test) < 50:
            continue
        auc, prec, npos = evaluate(spec, train, test)
        rows.append({"cut": cut, "n_train": len(train), "n_test": len(test),
                     "test_pos": npos, "auc": auc, "prec_top10": prec})
    C = pd.DataFrame(rows)
    print(C.round(4).to_string(index=False))
    print(f"\nAUC mean across folds: {C.auc.mean():.4f}   sd {C.auc.std():.4f}")

    section("4.4  Side by side")
    comp = pd.DataFrame({
        "protocol": ["shipped model, in-sample",
                     "A: random 70/30 (x25)",
                     "B: rolling-origin, as-is",
                     "C: rolling-origin, mature test only"],
        "auc": [auc_in, A.auc.mean(), B.auc.mean(), C.auc.mean()],
        "prec_top10": [prec_in, A.prec_top10.mean(), B.prec_top10.mean(), C.prec_top10.mean()],
    })
    comp["lift_vs_base"] = (comp.prec_top10 / base_rate).round(2)
    print(comp.round(4).to_string(index=False))
    print(f"\nbase rate = {base_rate:.4f}")
    print(f"\nRandom-split AUC minus out-of-time AUC: {A.auc.mean() - B.auc.mean():+.4f}")

    finding(
        "MY HYPOTHESIS FROM STEP 2 IS WRONG, and I am leaving it in the repo "
        "rather than quietly deleting it. I predicted the random split would "
        "flatter the model relative to an out-of-time split. It does not: random "
        f"gives {A.auc.mean():.3f}, out-of-time gives {B.auc.mean():.3f}. The out-of-time "
        "number is if anything slightly HIGHER. Dropping censored rows from the "
        f"test set (protocol C, {C.auc.mean():.3f}) barely moves it either. So label "
        "censoring is a real data-quality defect -- step 2 stands on its own -- but "
        "it is NOT the thing that would have killed the earlier effort."
    )
    finding(
        f"The real gap is not between evaluation protocols, it is between in-sample "
        f"and ANY out-of-sample estimate: {auc_in:.3f} in-sample against ~{B.auc.mean():.2f} "
        f"however you hold data out, and top-decile lift falling from {prec_in / base_rate:.1f}x "
        f"to ~{B.prec_top10.mean() / base_rate:.1f}x. Whoever got excited about this model was "
        "almost certainly quoting a number measured on rows the model had already "
        "seen. That is a more mundane explanation of the folklore than mine, and it "
        "fits the evidence better. Step 5 nails down the honest number."
    )


if __name__ == "__main__":
    main()
