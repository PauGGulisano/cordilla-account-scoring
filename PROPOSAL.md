# Cordilla account scoring — audit and serving proposal

## 1. Problem framing

The ask was "a dashboard so reps stop guessing which accounts to call." The
decision underneath it is narrower: **an SDR at the start of a week choosing ~30
accounts out of tens of thousands of untouched ones.** Nobody reads a dashboard;
they take a list and start dialling. The output has to be a week of work, not a
display.

What would tell us it is helping: conversion on worked accounts against a
**held-out control from the same eligible pool**. Not logins, not rep
satisfaction, and specifically not "the top accounts converted well" — the top
of any list converts above average whether or not the ranking is any good. That
is likely what went wrong before: the expensive failure was not a bad model but
an **unmeasurable** one, with no control and therefore no mechanism to notice,
only anecdotes accumulating until the effort died of embarrassment.

## 2. Model audit

Six scripts in `audit/`. `model/model.pkl` is never refitted; steps 4–6 fit
spec-identical clones (`sklearn.base.clone`, nothing tuned) purely to get honest
out-of-sample estimates, which cannot be obtained otherwise.

What's clean: no duplicate keys, no train/score overlap, no impossible values,
no unseen categorical levels. The trap is not a corrupted CSV.

**1 — 8.4% of the labels cannot be true.** The target is "converted within 90
days of snapshot", yet 101 rows have snapshots less than 90 days before
2026-08-01. Their window has not closed and all 101 are recorded as `0`:
censored outcomes written down as negatives, hiding ~7 conversions. That slice
skews marketing-warm and sales-untouched (+33% MQLs, −21% sales contacts) — the
profile of an account a rep should be calling.

**2 — the intent imputation is a directional error.** `intent_score` is missing
on 40% of rows, and coverage itself predicts conversion (8.2% vs 3.9%). Median
imputation presents an uncovered account as *average* rather than *unknown*,
scoring it 1.41x its true rate against 0.89x for covered ones. I expected this
to poison the top of the list and checked — it does not, since a high score
needs a high observed intent value. One-line v2 fix:
`SimpleImputer(add_indicator=True)`.

**3 — the headline number is in-sample.** AUC 0.759 is measured on the 1,200
rows the model was fit on. Honest discrimination is **0.567** (repeated 5-fold
CV, sd 0.072). There is real signal — a permutation test puts it above the null
at p < 0.05 — but the train/test gap is +0.19 on a model that is only 40 trees
at depth 2. That is a sample-size problem (78 positives, 9 features), not a
tuning problem.

**4 — it loses to sorting on one column.** A rep works the top of a list, so the
metric is conversions captured there. Pooled out-of-fold over all 1,200 rows:

| ranker | top 5% | top 10% |
|---|---|---|
| **model.pkl** | **0.90x** | **1.12x** |
| sort by `sales_contacts_90d` | 1.85x | 1.88x |
| sort by `web_touchpoints_90d` | 1.79x | 1.83x |

In the top 120 accounts, one column finds **14.7** conversions, the model
**8.7**, random **7.8**. The model loses in **0 of 20** repeats.

**5 — on cold accounts it is at chance, and I know why.** The fair objection to
finding 4 is that `sales_contacts_90d` records judgement a human already
applied, and is zero across the untouched population anyway. Re-running on the
487 cold accounts: model AUC **0.472** (bootstrap CI [0.30, 0.53]), top-decile
lift **0.58x** — below random — against 2.83x for `web_touchpoints_90d` alone.
Permutation importance explains it: `sales_contacts_90d` carries **29.8%** of
the model's weight, and the two populations are identical on every other
feature. **The model is partly answering "who has sales already engaged?" when
the question is "who should they engage next?"**

**Would I ship these scores? No.** Not because the model is fraudulent — it has
real signal — but because the decision it exists to improve is already better
served by a sort on an existing column. I would not trust any per-account
probability (miscalibrated), any ranking of cold accounts (at chance), or the
0.759. **Honest limit:** 23 conversions in 487 cold accounts makes these
intervals wide, so I cannot prove the model is *worse* than random — only that
it is not distinguishable from random while a single existing column is. The
burden of proof sits with the thing that costs a project.

## 3. AI-assisted serving design

`serving/build_worklist.py` scores all 300 accounts and produces a week of
outbound built as an experiment. `--show-prompt` prints the exact LLM prompt.

**A freshness gate first.** The activity columns are 90-day windows measured
from each account's own snapshot, and the batch's median snapshot age is 121
days. **102 of 300 accounts (34%) carry evidence whose window closed months
ago** — median 332 days. The model cannot see this: `snapshot_date` is not one
of its inputs. They route to re-verification, not to a rep — a data problem
wearing a sales problem's clothes.

**Cohorts, not accounts, and not score bands.** The rest group into four
evidence patterns — active evaluation, stalled trial, self-directed research,
vendor-intent-only — plus a "nothing to build a call around" bucket that is not
called, with the reason stated. Grouping by score band was unavailable: the
audit showed the score does not rank.

**What the AI does.** Per cohort it receives aggregate statistics only — no
rows, no ids, no company names — and returns a hypothesis for why the pattern
might mean in-market, a matching opening, and a **disqualifier**: one checkable
condition that kills the account in under a minute. The constraint is
deliberate; an LLM handed account rows invents facts about named companies, and
one hallucinated detail in front of a rep costs more trust than the list earns.
The disqualifier is the part I would defend hardest — every scoring system tells
reps what to do, almost none tell them how to find out they were wrong.

**The experiment is the deliverable.** Eligible accounts randomise into a
champion arm ranked by `web_touchpoints_90d`, a challenger ranked by
`model.pkl`, and an untouched holdout. Champion vs challenger asks *is the model
worth anything?*; both vs holdout asks what nobody asked last time, *is this
beating leaving the accounts alone?* The script reports its own power: ~861
accounts per arm to detect a 1.7x difference, about **29 weeks** of
accumulation. Better on the first page than letting someone declare victory in
week three.

## 4. Productionization and trust

**Why an account is listed** is answerable in one sentence by construction: it
is in a cohort, the cohort has a stated evidence pattern, and that pattern is
printed beside it. No SHAP plot — reps do not need a model explained, they need
a claim they can disagree with.

**Trust the evidence pattern**, which is raw data rather than inference.
Double-check anything with a snapshot over 90 days old — most of the batch — and
treat vendor-intent-only as research. **The numeric score is not shown to reps
at all**: a number on a screen gets trusted regardless of a footnote, and this
one is miscalibrated and at chance where it would be used.

**Staying current** means fixing inputs, not retraining. The freshness gate ages
accounts out of callable cohorts automatically. Finding 1 needs a standing rule
too: exclude rows whose 90-day window has not closed from any future training
set.

**Inside Salesforce or outside?** *Inside* wins on adoption, usually what kills
these things: reps live there, and work gets logged where the activity data
comes from, closing the measurement loop for free. It loses on discipline — a
score field is a number anyone can sort by and quote in a QBR stripped of every
caveat here, the exact misuse this audit argues against. *Outside*, a weekly
digest, wins on framing: confidence levels and disqualifiers travel with it, and
it protects the holdout, which a self-service list view does not — if reps can
sort the whole table, they will work the control.

**Where I land:** the *reasoning* lives outside Salesforce, the *work* lives
inside it. The digest goes to the SDR manager carrying hypotheses and caveats.
What lands in Salesforce is plain campaign membership — this account, this week,
this cohort, disqualifier in a text field — and no score field. Reps never leave
their workflow, nobody sorts by a score that should not be sorted on, and the
holdout survives. If the model wins its arm over two quarters, a score field
becomes reasonable to discuss. Not before.
