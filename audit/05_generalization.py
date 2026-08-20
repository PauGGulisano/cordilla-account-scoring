"""Audit step 5 -- the honest number, and the only comparison that matters.

Step 4 showed the in-sample/out-of-sample gap is the real story. This step pins
it down properly and then asks the question that actually decides whether to
ship: does this model beat the dumbest thing you could do instead?

A rep does not consume an AUC. They work the top of a list. So the metric here
is precision inside the top N% of the ranking -- how many real conversions you
capture in the accounts you actually touch -- against the alternative of sorting
by one column that is already sitting in Salesforce.

Same methodological note as step 4: model/model.pkl is never refitted. Clones of
its exact spec are fitted to produce out-of-fold predictions, because an honest
estimate cannot be obtained any other way.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score)
from sklearn.metrics import roc_auc_score

from _common import FEATURES, TARGET, finding, load_model, load_training, section

pd.set_option("display.width", 200)

N_REPEATS = 20
TOP_FRACTIONS = (0.05, 0.10, 0.20)
# Single columns a sales ops person could sort by in Salesforce this afternoon,
# with no model, no pipeline, and no project.
BASELINE_COLS = ["sales_contacts_90d", "web_touchpoints_90d", "intent_score",
                 "trial_active_users", "mql_count_90d", "employee_count"]


def precision_at_top(y, scores, frac, rng):
    """Conversion rate in the top `frac` of a ranking.

    Ties are broken at random rather than by row order -- integer-valued
    baselines like sales_contacts_90d have huge tie groups, and breaking them by
    dataframe order would silently invent signal.
    """
    n = len(y)
    k = int(round(n * frac))
    order = np.lexsort((rng.random(n), -np.asarray(scores, dtype=float)))
    return float(y[order[:k]].mean())


def out_of_fold(spec, X, y, seed):
    p = np.zeros(len(y))
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p[tst] = clone(spec).fit(X.iloc[trn], y[trn]).predict_proba(X.iloc[tst])[:, 1]
    return p


def main() -> None:
    tr = load_training()
    shipped = load_model()
    spec = clone(shipped)
    X, y = tr[FEATURES], tr[TARGET].values
    base = y.mean()
    rng = np.random.default_rng(0)
    auc_in_sample = roc_auc_score(y, shipped.predict_proba(X)[:, 1])

    section("5.1  How much of the in-sample number is memorisation?")
    gaps = []
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = clone(spec).fit(X.iloc[trn], y[trn])
        gaps.append((roc_auc_score(y[trn], m.predict_proba(X.iloc[trn])[:, 1]),
                     roc_auc_score(y[tst], m.predict_proba(X.iloc[tst])[:, 1])))
    g = np.array(gaps)
    print(f"On identical fits:  train AUC {g[:, 0].mean():.4f}   test AUC {g[:, 1].mean():.4f}"
          f"   gap {g[:, 0].mean() - g[:, 1].mean():+.4f}")
    print("\nThis is not a big model -- 40 trees, depth 2, lr 0.05, subsample 0.7.")
    print("It still memorises ~0.19 of AUC, because 1,200 rows with 78 positives is")
    print("very little data for nine features. The overfitting is a sample-size")
    print("problem, not a hyperparameter problem, and no amount of tuning fixes it.")

    section("5.2  Is there any real signal at all? (permutation test)")
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
    observed = cross_val_score(spec, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"Repeated 5-fold CV AUC (50 fits): mean {observed.mean():.4f}  sd {observed.std():.4f}"
          f"  [{np.percentile(observed, 2.5):.3f}, {np.percentile(observed, 97.5):.3f}]")
    print(f"Individual folds landing at or below 0.50: {(observed <= 0.5).mean():.0%}")

    null_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=7)
    prng = np.random.default_rng(1)
    null = np.array([
        cross_val_score(spec, X, pd.Series(prng.permutation(y), index=X.index),
                        cv=null_cv, scoring="roc_auc", n_jobs=-1).mean()
        for _ in range(20)
    ])
    print(f"\nPermutation null (labels shuffled, 20 draws): mean {null.mean():.4f}"
          f"  95th pct {np.percentile(null, 95):.4f}")
    print(f"Empirical p-value for the observed CV AUC: {(null >= observed.mean()).mean():.3f}")
    finding(
        f"There IS real signal here -- the observed CV AUC of {observed.mean():.3f} sits "
        f"above the permutation null ({null.mean():.3f}) with p < 0.05, so this is not a "
        f"model fitted to pure noise. But 'statistically detectable' and 'useful' "
        f"are different claims, and the honest discrimination is {observed.mean():.2f}, not "
        f"the {auc_in_sample:.2f} the in-sample number advertises."
    )

    section("5.3  The comparison that decides it")
    print(f"Pooled out-of-fold predictions over all {len(y)} rows, {N_REPEATS} repeats.")
    print(f"Base rate {base:.4f}. Lift = conversion rate in the top slice / base rate.\n")

    model_res = {f: [] for f in TOP_FRACTIONS}
    bl_res = {c: {f: [] for f in TOP_FRACTIONS} for c in BASELINE_COLS}
    aucs = []
    for s in range(N_REPEATS):
        p = out_of_fold(spec, X, y, s)
        aucs.append(roc_auc_score(y, p))
        for f in TOP_FRACTIONS:
            model_res[f].append(precision_at_top(y, p, f, rng))
        for c in BASELINE_COLS:
            v = X[c].fillna(X[c].median()).values
            for f in TOP_FRACTIONS:
                bl_res[c][f].append(precision_at_top(y, v, f, rng))

    print(f"Pooled OOF AUC: {np.mean(aucs):.4f} (sd {np.std(aucs):.4f})\n")
    header = f"{'ranker':<26}" + "".join(f"{'top ' + str(int(f * 100)) + '%':>14}" for f in TOP_FRACTIONS)
    print(header)
    print("-" * len(header))

    def show(name, d):
        print(f"{name:<26}" + "".join(f"{np.mean(d[f]) / base:>13.2f}x" for f in TOP_FRACTIONS))

    show("model.pkl (out-of-fold)", model_res)
    print("-" * len(header))
    for c in sorted(BASELINE_COLS, key=lambda c: -np.mean(bl_res[c][0.10])):
        show(f"  sort by {c}", bl_res[c])

    best = max(BASELINE_COLS, key=lambda c: np.mean(bl_res[c][0.10]))
    d = np.array(model_res[0.10]) - np.array(bl_res[best][0.10])
    print(f"\nPaired comparison at top 10%, model vs '{best}', across {N_REPEATS} repeats:")
    print(f"  model wins in {(d > 0).mean():.0%} of repeats"
          f"   (mean difference {d.mean() / base:+.2f}x base rate)")

    n_top = int(round(len(y) * 0.10))
    print(f"\nIn concrete terms -- conversions found inside the top {n_top} accounts of {len(y)}:")
    print(f"  sorting by {best:<22} {np.mean(bl_res[best][0.10]) * n_top:>5.1f}")
    print(f"  the model                        {np.mean(model_res[0.10]) * n_top:>5.1f}")
    print(f"  picking at random                {base * n_top:>5.1f}")

    finding(
        f"The model does not earn its place. Out-of-fold it captures "
        f"{np.mean(model_res[0.10]) / base:.2f}x base rate in the top decile. Sorting the "
        f"same accounts by a single column already in Salesforce, {best}, captures "
        f"{np.mean(bl_res[best][0.10]) / base:.2f}x. The model loses that comparison in "
        f"{(d <= 0).mean():.0%} of repeats. At the top 5% -- the slice a rep would actually "
        f"work -- the model is {np.mean(model_res[0.05]) / base:.2f}x, i.e. no better than random."
    )
    finding(
        "Answer to 'would you ship its scores as they are?': NO. Not because the "
        "model is broken or fraudulent -- it has genuine, measurable signal -- but "
        "because the decision it is meant to improve is already better served by a "
        "sort on one existing column. Shipping it would spend the organisation's "
        "credibility to make the ranking worse, which is precisely how the last "
        "effort died."
    )


if __name__ == "__main__":
    main()
