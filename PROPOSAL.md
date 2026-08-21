# Cordilla account scoring — audit and serving proposal

## 1. Problem framing

The ask was "a dashboard so reps stop guessing which accounts to call" — a
narrower decision sits underneath it: **an SDR at the start of a week choosing
~30 accounts out of tens of thousands untouched.** Nobody reads a dashboard;
they take a list and dial — the output has to be a week of work, not a
display.

What would tell us it is helping: conversion on worked accounts against a
**held-out control from the same eligible pool** — not logins, not
satisfaction, and specifically not "the top accounts converted well," since
the top of any list converts above average regardless of the ranking's
quality. That is likely what went wrong before: the expensive failure was not
a bad model but an **unmeasurable** one, with no control and so no way to
notice, only anecdotes accumulating until the effort died of embarrassment.

## 2. Model audit

Seven scripts in `audit/`. `model/model.pkl` is never refitted; steps 4–6 fit
spec-identical clones (`sklearn.base.clone`, nothing tuned) purely for honest
out-of-sample estimates.

What's clean: no duplicate keys, no train/score overlap, no impossible values,
no unseen categorical levels — the trap is not a corrupted CSV.

**1 — two data defects, both directional.** 101 rows (8.4%) have snapshots
under 90 days old — the window has not closed, yet all are recorded as `0`,
hiding ~7 conversions and skewing marketing-warm, sales-untouched (+33% MQLs,
−21% sales contacts). Separately, `intent_score` is missing on 40% of rows and
predicts conversion on its own (8.2% vs 3.9%); median imputation scores
uncovered accounts as *average*, 1.41x their true rate versus 0.89x for
covered ones, an error confined to the middle of the ranking. One-line fix:
`SimpleImputer(add_indicator=True)`.

**2 — the headline number is in-sample.** AUC 0.759 comes from the 1,200 rows
the model was fit on; honest discrimination is **0.567** (5-fold CV, sd
0.072), with real signal above a permutation null (p < 0.05) but a +0.19
train/test gap on just 40 trees at depth 2 — a sample-size problem (78
positives, 9 features), not a tuning one.

**3 — it loses to sorting on one column.** A rep works the top of a list, so the
metric is conversions captured there. Pooled out-of-fold over all 1,200 rows:

| ranker | top 5% | top 10% |
|---|---|---|
| **model.pkl** | **0.90x** | **1.12x** |
| sort by `sales_contacts_90d` | 1.85x | 1.88x |
| sort by `web_touchpoints_90d` | 1.79x | 1.83x |

In the top 120 accounts, one column finds **14.7** conversions, the model
**8.7**, random **7.8** — the model loses in **0 of 20** repeats.

**4 — on cold accounts it is at chance, and I know why.** The fair objection to
finding 3: `sales_contacts_90d` records judgement a human already applied,
and is zero across the untouched population. On the 487 cold accounts:
model AUC **0.472** (bootstrap CI [0.30, 0.53]),
top-decile lift **0.58x** — below random — against 2.83x for
`web_touchpoints_90d` alone. Permutation importance explains why:
`sales_contacts_90d` carries **29.8%** of the model's weight, and the two
populations are identical on every other feature — it is partly answering
*who has sales already engaged*, not *who should they engage next*.

**Would I ship these scores? No.** The model has real signal, but the
decision it exists to improve is already better served by a sort on an
existing column, and I would not trust any per-account probability
(miscalibrated), any ranking of cold accounts (at chance), or the 0.759.
**Honest limit:** with 23 conversions in 487 cold accounts the intervals are
wide — I cannot prove the model is *worse* than random, only indistinguishable
from it while a single column is not. The burden of proof sits with the thing
that costs a project.

## 3. AI-assisted serving design

`serving/build_worklist.py` scores all 300 accounts into a week of outbound
built as an experiment; `--show-prompt` prints the exact LLM prompt.

**A freshness gate first.** The activity columns are 90-day windows measured
from each account's own snapshot. **102 of 300 accounts (34%) carry evidence
whose window closed months ago** — median 332 days, invisible to the model
since `snapshot_date` is not one of its inputs. They route to re-verification,
not to a rep: a data problem wearing a sales problem's clothes.

**Cohorts, not accounts, and not score bands.** The rest group into four
evidence patterns (active evaluation, stalled trial, self-directed research,
vendor-intent-only) plus a "nothing to build a call around" bucket, not
called. Score bands were unavailable — the audit showed the score does not
rank.

**What the AI does.** Per cohort it receives aggregate statistics only — no
rows, no ids, no company names — and returns a hypothesis for why the pattern
might mean in-market, an opening to match, and a **disqualifier**: one
checkable condition that kills the account in under a minute. The constraint
is deliberate: an LLM handed account rows invents facts about named companies,
and one hallucination costs more trust than the list earns. This is the part
I'd defend hardest — every scoring system tells reps what to do, almost none
how to find out they were wrong.

**The experiment is the deliverable.** Eligible accounts randomise into a
champion arm ranked by `web_touchpoints_90d`, a challenger ranked by
`model.pkl`, and an untouched holdout: champion vs challenger asks if the
model is worth anything, both vs holdout ask what nobody asked last time —
does this beat leaving accounts alone? The script also reports its own power:
~861 accounts per arm to detect a 1.7x difference, ~29 weeks, so no one
declares victory in week three.

## 4. Productionization and trust

**Why an account is listed** is one sentence: it is in a cohort with a stated
evidence pattern, printed beside it. No SHAP plot — reps need a claim they can
disagree with, not a model explained.

**Trust the evidence pattern**, raw data rather than inference; double-check
anything with a snapshot over 90 days old (most of the batch) and treat
vendor-intent-only as research. **The numeric score is not shown to reps at
all** — a number on a screen gets trusted regardless of a footnote, and this
one is miscalibrated and at chance where it matters.

**Staying current** means fixing inputs, not retraining: the freshness gate
ages accounts out of callable cohorts automatically, and finding 1 needs a
standing rule too — exclude rows whose window has not closed from future
training.

**Inside Salesforce or outside?** *Inside* wins on adoption: reps live there,
and work gets logged where the activity data comes from, closing the
measurement loop for free. It loses on discipline: a
score field is a number anyone can sort and quote in a QBR, stripped of every
caveat here — the exact misuse this audit argues against. *Outside*, a weekly
digest, wins on framing — confidence levels and disqualifiers travel with it —
and protects the holdout, which a sortable list view would let reps quietly
work.

**Where I land:** *reasoning* lives outside Salesforce, *work* lives inside it.
The digest goes to the SDR manager carrying hypotheses and caveats; what lands
in Salesforce is plain campaign membership — account, week, cohort,
disqualifier in a text field — no score. Reps stay in their workflow, nobody
sorts by a score that should not exist, and the holdout survives. If the
model wins its arm over two quarters, a score field becomes worth discussing.
Not before.
