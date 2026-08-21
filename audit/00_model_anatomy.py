"""Audit step 0 -- what is this object, mechanically, before judging it.

The other five scripts ask whether the model performs. This one opens it up: 40
trees, depth 2, is small enough to read every split by hand rather than infer
behaviour from aggregate metrics. Two things found here explain WHY the honest
AUC in step 5 (0.567) is so much lower than the in-sample number (0.759), in a
form that does not require a statistics background to follow.
"""
import numpy as np
import pandas as pd
from scipy.special import expit

from _common import FEATURES, TARGET, finding, load_model, load_training, section

pd.set_option("display.width", 220)


def render_tree(tree, names, node=0, depth=0, prefix="") -> None:
    t = tree.tree_
    pad = "    " * depth
    if t.children_left[node] == -1:
        print(f"{pad}{prefix}leaf: {t.value[node].ravel()[0]:+.4f}")
        return
    f, thr = names[t.feature[node]], t.threshold[node]
    print(f"{pad}{prefix}if {f} <= {thr:.4f}")
    render_tree(tree, names, t.children_left[node], depth + 1, "then ")
    render_tree(tree, names, t.children_right[node], depth + 1, "else ")


def main() -> None:
    m = load_model()
    tr = load_training()
    X, y = tr[FEATURES], tr[TARGET].values
    pre, clf = m.named_steps["pre"], m.named_steps["clf"]
    names = list(pre.get_feature_names_out())

    section("0.1  What predict_proba actually returns")
    print(f"Estimator: {type(clf).__name__}   loss: {clf.loss}")
    print(f"predict_proba[:, 1] = P({TARGET} = 1), i.e. converts within 90 days")
    print("of THAT ACCOUNT'S OWN snapshot_date -- not 90 days from today.")
    base_logodds = np.log(y.mean() / (1 - y.mean()))
    print(f"\nEvery prediction is: sigmoid({base_logodds:.4f} + {clf.learning_rate} "
          f"* sum of {clf.n_estimators} tree outputs)")
    print(f"{base_logodds:.4f} is log-odds of the training base rate ({y.mean():.4f}) -- "
          f"the model starts every account there and shallow trees nudge it.")

    section("0.2  What the preprocessing does to missing intent_score")
    imp = pre.named_transformers_["num"]
    fill = dict(zip(imp.feature_names_in_, imp.statistics_))
    print("SimpleImputer(strategy='median') learned fill values:")
    for col, v in fill.items():
        n_missing = X[col].isna().sum()
        flag = f"   <-- fills {n_missing} rows ({n_missing / len(X):.1%})" if n_missing else ""
        print(f"    {col:22s} {v:g}{flag}")

    section("0.3  Reading all 40 trees -- a memorised band, in plain sight")
    print("Printing every tree because at depth 2 this is genuinely readable.\n")
    for i, tree in enumerate(clf.estimators_.ravel()):
        print(f"--- tree {i:02d} " + "-" * 60)
        render_tree(tree, names)

    intent_idx = names.index("num__intent_score")
    thresholds = sorted({
        t.tree_.threshold[i] for t in clf.estimators_.ravel()
        for i in range(t.tree_.node_count) if t.tree_.feature[i] == intent_idx
    })
    print(f"\nAll intent_score split points used anywhere in the ensemble:")
    print(f"  {[round(x, 2) for x in thresholds]}")

    band = tr[(tr.intent_score > 22.75) & (tr.intent_score <= 24.25)]
    neighbours = tr[(tr.intent_score > 20) & (tr.intent_score <= 27) & ~tr.index.isin(band.index)]
    print(f"\nTrees 01 and 06 both isolate intent_score in (22.75, 24.25] and assign it "
          f"a leaf of +3.66 -- the single largest leaf value in the whole ensemble.")
    print(f"Training rows actually inside that 1.5-point-wide band: {len(band)}")
    print(f"  conversions: {int(band[TARGET].sum())}   rate: {band[TARGET].mean():.3f}"
          f"   (file base rate {y.mean():.3f})")
    print(f"Immediate neighbours (intent 20-27, band excluded): n={len(neighbours)}"
          f"   rate={neighbours[TARGET].mean():.3f}")
    finding(
        f"Two of the model's 40 trees exist to reward a band of intent_score only "
        f"1.5 points wide, built from {len(band)} training rows -- this is what "
        f"memorisation looks like when the model is small enough to read directly, "
        f"the same mechanism step 5 measures indirectly as a 0.19 train/test AUC "
        f"gap. There is no plausible mechanism by which intent=23.6 should be worth "
        f"3x intent=24.8; the trees found seven positive labels sitting close "
        f"together and built a rule around them."
    )

    imputed_at = fill["intent_score"]
    lo = max(x for x in thresholds if x < imputed_at)
    hi = min(x for x in thresholds if x > imputed_at)
    finding(
        f"The imputed value for missing intent_score is {imputed_at:g}, landing "
        f"between the ensemble's {lo:.2f} and {hi:.2f} split points -- one bin away "
        f"from the memorised band above. The 40.2% of rows with no vendor coverage "
        f"are not just mis-scored on average (audit step 3 measures that); they are "
        f"one median shift away from being routed straight into a rule fit to seven "
        f"coincidental rows. This is a fragility a single retrain with a different "
        f"random seed could move in either direction."
    )

    section("0.4  Is the score even monotonic in its top feature?")
    base_row = {c: (X[c].mode().iloc[0] if X[c].dtype == object else X[c].median()) for c in FEATURES}
    grid = np.arange(2, 85, 2.0)
    probs = []
    for v in grid:
        r = dict(base_row)
        r["intent_score"] = v
        probs.append(m.predict_proba(pd.DataFrame([r])[FEATURES])[0, 1])
    probs = np.array(probs)
    sign_changes = int((np.diff(np.sign(np.diff(probs))) != 0).sum())
    print("intent_score held on a grid, every other feature at its median/mode:")
    for v, p in zip(grid, probs):
        if v % 8 == 0 or v < 6:
            print(f"  intent={v:5.1f}  p={p:.4f}")
    print(f"\nDirection changes along the curve: {sign_changes}")
    low_p, mid_p = probs[1], probs[12]
    finding(
        f"The score is not monotonic in intent_score, its single most important "
        f"feature by impurity (27% of total importance): p(intent=4)={low_p:.3f} "
        f"is HIGHER than p(intent=26)={mid_p:.3f}, with {sign_changes} direction "
        f"changes across the range. To be fair to whoever built this: the "
        f"underlying data is not monotonic either (conversion by intent decile "
        f"swings 1.4% / 13.0% / 2.9% / 11.1% on ~73 rows per decile), so the model "
        f"is not inventing noise, it is faithfully encoding it. But 'faithfully "
        f"encodes decile-level noise' is a description of overfitting, not of a "
        f"usable ranking signal."
    )

    section("0.5  What its own top scores are actually made of")
    tr2 = tr.assign(p=m.predict_proba(X)[:, 1])
    top10 = tr2.nlargest(10, "p")[["account_id", "p", "employee_count", "intent_score",
                                   "web_touchpoints_90d", "sales_contacts_90d",
                                   "trial_active_users", TARGET]]
    print(top10.round(3).to_string(index=False))
    top120 = tr2.nlargest(120, "p")
    print(f"\ntop-120 mean sales_contacts_90d   : {top120.sales_contacts_90d.mean():.2f}"
          f"   (file mean {tr.sales_contacts_90d.mean():.2f})")
    print(f"top-120 mean web_touchpoints_90d  : {top120.web_touchpoints_90d.mean():.2f}"
          f"   (file mean {tr.web_touchpoints_90d.mean():.2f})")
    print(f"top-120 share with zero sales contacts: {(top120.sales_contacts_90d == 0).mean():.1%}"
          f"   (file {(tr.sales_contacts_90d == 0).mean():.1%})")
    finding(
        "The model's own highest-scoring training account (ACC-00560, p=0.270) has "
        "1,030 employees, 5 sales contacts in the window, and ZERO web "
        "touchpoints. The top-120 is enriched for sales_contacts_90d (3.25 vs a "
        "file mean of 1.60) and under-represents untouched accounts almost 2x "
        "versus the file. This is not an inference from aggregate importance "
        "scores -- it is what the model's own favourite accounts look like, and "
        "it is the same reliance on prior rep attention that step 6 later shows "
        "collapses to chance once those accounts are excluded."
    )

    section("0.6  The output range, and why a rep should never read it as a probability")
    p = m.predict_proba(X)[:, 1]
    print(p_summary := pd.Series(p).describe(percentiles=[.01, .25, .5, .75, .95, .99]).round(4))
    print(f"\nEvery account in the training file is predicted between "
          f"{p.min():.1%} and {p.max():.1%}. With learning_rate={clf.learning_rate} "
          f"and {clf.n_estimators} shallow trees, the ensemble cannot reach further "
          f"from the {expit(base_logodds):.1%} base rate than that by construction.")
    print("The decision this model is meant to inform is a RANKING decision -- order,")
    print("not magnitude -- but a number that looks like a probability gets read as")
    print("one regardless. Nothing here ever earns a rep's trust as 'a 25% chance'.")


if __name__ == "__main__":
    main()
