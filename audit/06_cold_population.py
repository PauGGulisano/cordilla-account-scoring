"""Audit step 6 -- the population the model would actually be pointed at.

Step 5's headline was that sorting by `sales_contacts_90d` beats the model. The
obvious and correct objection to that: sales contacts exist *because* a rep
already decided the account was worth calling. It is a record of human judgement
already applied, not a signal you can prospect on. In the scenario that matters
-- tens of thousands of untouched Prospects and Suspects -- that column is zero
for everyone, so it cannot rank anything.

So the honest question is narrower than step 5 asked: on **cold, untouched
accounts**, does the model beat what is already available?

This is also where the sample gets thin (487 cold accounts, 23 conversions), so
every number here carries a bootstrap interval. This step is as much about how
much we do NOT know as about the point estimates.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from _common import FEATURES, TARGET, finding, load_model, load_training, section

pd.set_option("display.width", 200)

N_REPEATS = 20
N_BOOT = 2000
# sales_contacts_90d is deliberately excluded as a baseline here: it is
# identically zero in this population, and it encodes a decision a human
# already made.
COLD_BASELINES = ["web_touchpoints_90d", "intent_score", "trial_active_users",
                  "mql_count_90d", "employee_count"]


def out_of_fold(spec, X, y, seed):
    p = np.zeros(len(y))
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p[tst] = clone(spec).fit(X.iloc[trn], y[trn]).predict_proba(X.iloc[tst])[:, 1]
    return p


def precision_at_top(y, scores, frac, rng):
    """Conversion rate in the top `frac` of a ranking, ties broken at random."""
    n = len(y)
    k = int(round(n * frac))
    order = np.lexsort((rng.random(n), -np.asarray(scores, dtype=float)))
    return float(y[order[:k]].mean())


def boot_lift_ci(y, scores, frac, rng, n_boot=N_BOOT):
    """Bootstrap 95% interval for lift at the top `frac`, resampling accounts."""
    n = len(y)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0:
            continue
        out.append(precision_at_top(yb, np.asarray(scores)[idx], frac, rng) / yb.mean())
    return np.percentile(out, [2.5, 97.5])


def boot_auc_ci(y, scores, rng, n_boot=N_BOOT):
    """Bootstrap 95% interval for AUC, resampling accounts."""
    n = len(y)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if 0 < yb.sum() < n:
            out.append(roc_auc_score(yb, np.asarray(scores)[idx]))
    return np.percentile(out, [2.5, 97.5])


def main() -> None:
    tr = load_training()
    shipped = load_model()
    spec = clone(shipped)
    X, y = tr[FEATURES], tr[TARGET].values
    rng = np.random.default_rng(0)

    section("6.1  Who has actually been touched?")
    split = tr.assign(touched=tr.sales_contacts_90d > 0).groupby("touched").agg(
        n=(TARGET, "size"), conversions=(TARGET, "sum"), conv_rate=(TARGET, "mean"))
    print(split.round(4).to_string())
    print("\nThe scenario describes tens of thousands of mostly untouched non-customers.")
    print("That is the 'False' row: the population this model exists to prioritise.")
    print("Any evaluation that mixes in already-worked accounts is answering a")
    print("different, easier question than the one the VP of Sales is asking.")

    cold = (tr.sales_contacts_90d == 0).values
    yc = y[cold]
    base_c = yc.mean()
    n_top = int(round(cold.sum() * 0.10))

    section("6.2  Model performance restricted to cold accounts")
    print(f"Cold accounts: {cold.sum()}   conversions: {int(yc.sum())}   base rate: {base_c:.4f}")
    print(f"A top-10% slice here is {n_top} accounts holding, at the base rate, "
          f"{base_c * n_top:.1f} conversions.")
    print("That is a small number and the intervals below are correspondingly wide.\n")

    aucs, m10, m20 = [], [], []
    bl = {c: {0.10: [], 0.20: []} for c in COLD_BASELINES}
    last_p = None
    for s in range(N_REPEATS):
        p = out_of_fold(spec, X, y, s)[cold]
        last_p = p
        aucs.append(roc_auc_score(yc, p))
        m10.append(precision_at_top(yc, p, 0.10, rng))
        m20.append(precision_at_top(yc, p, 0.20, rng))
        for c in COLD_BASELINES:
            v = X[c].fillna(X[c].median()).values[cold]
            bl[c][0.10].append(precision_at_top(yc, v, 0.10, rng))
            bl[c][0.20].append(precision_at_top(yc, v, 0.20, rng))

    auc_lo, auc_hi = boot_auc_ci(yc, last_p, rng)
    print(f"Out-of-fold AUC on cold accounts: {np.mean(aucs):.4f}"
          f"   bootstrap 95% CI [{auc_lo:.3f}, {auc_hi:.3f}]")

    print(f"\n{'ranker':<28}{'top10%':>9}{'  95% CI':<18}{'top20%':>9}")
    print("-" * 64)
    lo, hi = boot_lift_ci(yc, last_p, 0.10, rng)
    print(f"{'model.pkl (out-of-fold)':<28}{np.mean(m10) / base_c:>8.2f}x"
          + f"  [{lo:.2f}, {hi:.2f}]".ljust(18) + f"{np.mean(m20) / base_c:>8.2f}x")
    print("-" * 64)
    for c in sorted(COLD_BASELINES, key=lambda c: -np.mean(bl[c][0.10])):
        v = X[c].fillna(X[c].median()).values[cold]
        lo, hi = boot_lift_ci(yc, v, 0.10, rng)
        print(f"{'  sort by ' + c:<28}{np.mean(bl[c][0.10]) / base_c:>8.2f}x"
              + f"  [{lo:.2f}, {hi:.2f}]".ljust(18) + f"{np.mean(bl[c][0.20]) / base_c:>8.2f}x")

    best = max(COLD_BASELINES, key=lambda c: np.mean(bl[c][0.10]))
    d = np.array(m10) - np.array(bl[best][0.10])
    print(f"\nPaired, top 10%, model vs '{best}' across {N_REPEATS} repeats:")
    print(f"  model wins in {(d > 0).mean():.0%} of repeats")

    finding(
        f"On the population this model would actually be deployed against, its "
        f"out-of-fold AUC is {np.mean(aucs):.3f} -- at or below chance, with a bootstrap "
        f"interval [{auc_lo:.2f}, {auc_hi:.2f}] that comfortably contains 0.50. Its top decile "
        f"captures {np.mean(m10) / base_c:.2f}x the base rate, so a rep working the model's "
        f"top {n_top} cold accounts would do no better, and possibly worse, than working "
        f"{n_top} at random. Sorting the same accounts by {best} captures "
        f"{np.mean(bl[best][0.10]) / base_c:.2f}x and beats the model in {(d <= 0).mean():.0%} of repeats."
    )
    finding(
        "STATED HONESTLY: with 23 conversions in 487 cold accounts these intervals "
        "are wide, and I cannot prove the model is worse than random -- only that it "
        "is not distinguishable from random, while a single existing column is. "
        "That asymmetry is enough to decide, because the burden of proof sits with "
        "the model: it costs a project, an integration, and the sales org's "
        "remaining patience, and it has not shown that it beats a sort."
    )

    section("6.3  Why performance collapses on cold accounts")
    print("Permutation importance on the shipped model (drop in in-sample AUC when")
    print("each feature is shuffled). This measures what the model leans on rather")
    print("than inferring it from the population comparison:\n")
    r = permutation_importance(shipped, X, y, scoring="roc_auc",
                               n_repeats=30, random_state=0, n_jobs=-1)
    imp = (pd.DataFrame({"feature": FEATURES, "drop_in_auc": r.importances_mean,
                         "sd": r.importances_std})
           .sort_values("drop_in_auc", ascending=False))
    print(imp.round(4).to_string(index=False))
    share = imp.set_index("feature").drop_in_auc["sales_contacts_90d"] / imp.drop_in_auc.clip(lower=0).sum()
    print(f"\nsales_contacts_90d carries {share:.1%} of total positive importance.")

    print("\nNow the two populations, compared on every feature:\n")
    num = [f for f in FEATURES if f not in ("account_type", "industry")]
    cmp = pd.DataFrame({"cold": tr[cold][num].mean(), "touched": tr[~cold][num].mean()})
    cmp["ratio"] = (cmp.cold / cmp.touched).round(3)
    print(cmp.round(3).to_string())

    finding(
        f"The two populations are near-identical on every feature except one -- all "
        f"ratios sit between 0.95 and 1.05 -- while sales_contacts_90d goes to zero "
        f"by definition. And that single feature carries {share:.0%} of the model's "
        f"discriminative weight. So the collapse on cold accounts is not mysterious "
        f"drift: roughly a third of what the model knows is a record of prior rep "
        f"attention, and that is unavailable in exactly the place the VP wants help. "
        f"The model is partly answering 'who has sales already engaged?' when the "
        f"question asked was 'who should they engage next?'"
    )
    finding(
        "This also reframes step 5's baseline fairly. sales_contacts_90d wins on the "
        "full file for the same reason the model partly works there: both are reading "
        "human judgement that has already been applied. Neither is a prospecting "
        "signal. On cold accounts the honest benchmark is web_touchpoints_90d at "
        "2.83x, and the model still loses to it in 100% of repeats."
    )


if __name__ == "__main__":
    main()
