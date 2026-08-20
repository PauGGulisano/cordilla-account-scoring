# Cordilla account scoring — audit and serving proposal

## 1. Problem framing

The ask was "build us a dashboard so reps stop guessing which accounts to call."
The decision underneath it is narrower and worth naming precisely: **an SDR, at
the start of a week, choosing roughly thirty accounts to work out of tens of
thousands of untouched Prospects, Suspects and Former Customers.** The SDR
manager makes the same decision one level up, allocating a team's week. Nobody
is going to sit and read a dashboard; they are going to take a list and start
dialling. So the output has to be a week of work, not a display.

What would tell us it is helping: conversion on worked accounts, measured
against a **held-out control drawn from the same eligible pool**. Not dashboard
logins, not rep satisfaction, not "the top accounts converted well" — that last
one is the trap, because the top of any list converts better than average
whether or not the ranking is any good. Without a control there is no way to
distinguish a model that works from a rep who was going to call good accounts
anyway.

I think this is exactly what went wrong the last time. The folklore says the
earlier effort "quietly lost credibility" a couple of quarters after launch and
nobody wrote up why. The expensive failure there was not a bad model — it was an
**unmeasurable** one. If nobody held out a control, there was never a mechanism
to notice the scores going stale, only a slow accumulation of reps' anecdotes
until the thing died of embarrassment. Any proposal that does not fix that is
proposing the same failure again.

## 2. Model audit

Code in `audit/`, six scripts, each printing what it checked and what it found.
`model/model.pkl` is never refitted. Steps 4–6 fit **spec-identical clones**
(`sklearn.base.clone`, nothing tuned) purely to obtain honest out-of-sample
estimates, which cannot be measured any other way. That is stated in the code
and I would state it in the room.

**What's clean.** No duplicate keys, no train/score overlap, no impossible
values, no unseen categorical levels. The trap is not a corrupted CSV.

**Finding 1 — 8.4% of the training labels cannot be true.** The target is
"converted within 90 days of snapshot", and 101 rows have a snapshot less than
90 days before 2026-08-01. Their window has not closed. All 101 are recorded as
`0`. These are censored outcomes written down as negatives; they understate the
base rate by 8.4% relative and hide roughly 7 conversions. The censored slice
also skews **marketing-warm and sales-untouched** (+33% MQLs, −21% sales
contacts), which is precisely the profile of an account a rep should be calling.

**Finding 2 — the intent imputation is a directional error.** `intent_score` is
missing on 40% of rows, and coverage itself predicts conversion (8.2% vs 3.9%,
a 2.1x gap). The pipeline median-imputes, so an uncovered account is presented
to the model as *average*, not *unknown*. Net effect: uncovered accounts scored
1.41x their true rate, covered accounts 0.89x. I expected this to poison the top
of the list and checked: it does not — the top decile is only 10.8% uncovered,
because a high score mostly requires a high observed intent value. The artefact
lives in the middle band. Cheapest fix for whoever owns v2 is
`SimpleImputer(add_indicator=True)`, one line.

**Finding 3 — the headline number is in-sample.** AUC 0.759 is measured on the
1,200 rows the model was fit on. Honest discrimination is **0.567** (repeated
5-fold CV, sd 0.072). There is genuine signal — a permutation test over 20 label
shuffles puts it above the null at p < 0.05, so this is not a model fitted to
noise, and I want to be fair to whoever built it. But the train/test gap is
+0.19 on a model that is only 40 trees at depth 2. That is a sample-size problem
(78 positives, 9 features), not a tuning problem.

**Finding 4 — it loses to sorting on one column.** This is the one that decides
it. A rep works the top of a list, so the metric is conversions captured in the
top slice. Pooled out-of-fold over all 1,200 rows:

| ranker | top 5% | top 10% |
|---|---|---|
| **model.pkl** | **0.90x** | **1.12x** |
| sort by `sales_contacts_90d` | 1.85x | 1.88x |
| sort by `web_touchpoints_90d` | 1.79x | 1.83x |

In the top 120 accounts: one column finds **14.7** conversions, the model finds
**8.7**, random finds **7.8**. The model loses in **0 of 20** repeats.

**Finding 5 — on cold accounts it is at chance, and I know why.** The fair
objection to Finding 4 is that `sales_contacts_90d` records judgement a human
already applied, and is zero across the untouched population anyway. So I
re-ran everything on the 487 cold accounts. The model's AUC there is **0.472**
(bootstrap CI [0.30, 0.53]) and its top decile captures **0.58x** the base rate
— below random. `web_touchpoints_90d` alone gets 2.83x. Permutation importance
explains it: `sales_contacts_90d` carries **29.8%** of the model's
discriminative weight, and the cold and touched populations are identical on
every other feature. About a third of what this model knows is a record of prior
rep attention. **It is partly answering "who has sales already engaged?" when
the question is "who should they engage next?"**

**Would I ship these scores? No.** Not because the model is fraudulent — it has
real, measurable signal — but because the decision it exists to improve is
already better served by a sort on an existing column. Shipping it would spend
the org's remaining credibility to make the ranking worse. What I would trust it
for: nothing operational today. What I would not trust: any per-account
probability (miscalibrated), any ranking of cold accounts (at chance), and
above all the 0.759.

**Honest limit.** 23 conversions in 487 cold accounts makes these intervals
wide. I cannot prove the model is *worse* than random — only that it is not
distinguishable from random while a single existing column is. I am comfortable
deciding on that asymmetry, because the burden of proof sits with the thing
that costs a project.

## 3. AI-assisted serving design

`serving/build_worklist.py` scores all 300 accounts and produces a week of
outbound built as an experiment. Run it with `--show-prompt` to see the exact
LLM prompt.

**A freshness gate first.** The activity columns are 90-day windows measured
from each account's own snapshot, and the batch has a median snapshot age of 121
days. **102 of 300 accounts (34%) carry evidence whose window closed months
ago** — median 332 days. The model cannot see this at all; `snapshot_date` is
not one of its inputs. Those accounts are routed to re-verification, not to a
rep: they are a data problem wearing a sales problem's clothes.

**Cohorts, not accounts, and not score bands.** The remaining accounts group
into four evidence patterns — active evaluation, stalled trial, self-directed
research, vendor-intent-only — plus an explicit "nothing to build a call around"
bucket that is *not* called, with the reason stated. Grouping by score band was
unavailable to me: the audit showed the score does not rank.

**What the AI actually does.** For each cohort it receives aggregate statistics
only — no account rows, no ids, no company names — and returns a hypothesis
about why that pattern might mean in-market, an opening that follows from it,
and, most importantly, a **disqualifier**: one checkable condition that kills the
account in under a minute. The constraint is deliberate. An LLM handed account
rows invents facts about named companies, and one hallucinated detail in front
of a rep costs more trust than the whole list earns. At cohort level the worst
case is a weak hypothesis a rep can argue with.

The disqualifier is the part I would defend hardest. Every scoring system tells
reps what to do; almost none tell them how to find out they were wrong quickly.
That is what converts a list into a learning loop.

**The experiment is the deliverable.** Eligible accounts are randomised into
three arms: a champion ranked by `web_touchpoints_90d` (the audit's winner), a
challenger ranked by `model.pkl`, and an untouched holdout. Champion vs
challenger answers *is the model worth anything?* Both vs holdout answers the
question nobody asked last time: *is any of this beating leaving the accounts
alone?* The model runs on every account, as asked — it just does not get to
drive the list until it wins the arm.

The script also reports its own statistical power, and the answer is
uncomfortable: at 30 accounts per arm and a ~4.7% base rate, detecting a 1.7x
difference at 80% power needs ~861 accounts per arm — about **29 weeks** of
accumulation. I would rather put that on the first page than let someone declare
victory in week three, which is roughly what happened last time.

## 4. Productionization and trust

**Why an account is on the list** is answerable in one sentence, by
construction: it is in a cohort, the cohort has a stated evidence pattern, and
the pattern is printed next to it. No SHAP plot, no feature attribution UI.
Reps do not need a model explained; they need a claim they can disagree with.

**What to trust and what to double-check.** Trust the evidence pattern — it is
raw data, not inference. Double-check anything whose snapshot is over 90 days
old, which is most of the batch, and treat the vendor-intent-only cohort as a
research task rather than a call. **The model's numeric score is deliberately
not shown to reps at all.** A number on a screen gets trusted regardless of a
footnote telling you not to, and this one is miscalibrated and at chance where
it would be used.

**Staying current** means fixing the input, not retraining the model. The
freshness gate is the mechanism: as snapshots age, accounts fall out of the
callable cohorts automatically and into re-verification. The label censoring
from Finding 1 also needs a rule — exclude rows whose 90-day window has not
closed from any future training set, rather than letting them in as zeros.

**Inside Salesforce or outside it?** The honest answer depends on which failure
you are more afraid of, so here is the trade rather than an assertion.

*Inside* wins on adoption, and adoption is usually what kills these things. Reps
live in Salesforce; a list view they already have open costs nothing to check,
and the work gets logged where the activity data comes from, which closes the
measurement loop for free. It loses on discipline: a score field is a number
sitting in a column that anyone can sort by, build a report on, and quote in a
QBR, stripped of every caveat in this document. Given an audit that says *do not
rank on this*, shipping a sortable score field is handing people the exact
misuse I am trying to prevent.

*Outside* — a weekly digest to the SDR manager — wins on framing. It arrives as
a considered set of plays with confidence levels and disqualifiers attached, and
the caveats travel with it. It also keeps the holdout intact, which a
self-service list view does not: if reps can sort the whole table, they will
work the control group.

**Where I land:** the *reasoning* lives outside Salesforce, the *work* lives
inside it. The weekly digest goes to the SDR manager as the artefact that
carries the hypotheses and the caveats. What lands in Salesforce is a plain
campaign membership — this account is on this week's list, in this cohort, with
the disqualifier in a text field — and no numeric score field at all. Reps never
leave their workflow; nobody can sort by a score that should not be sorted on;
the holdout survives. If the model wins its arm over the next two quarters, a
score field becomes a reasonable thing to discuss. Not before.
