# Research log

Kept as I go. Hypotheses, what I checked, what came back, dead ends, and the
specific AI prompts behind each decision.

AI tooling used: **Claude Code (Opus)** in VS Code, on my own account. Every
prompt below is what I actually typed, not a reconstruction.

---

## Entry 1 — Framing before opening the notebook

The brief hands over a solution ("build a dashboard") with no stated objective.
Before any code I wrote down what I would need to know for "good" to mean
anything:

- Who decides what, based on this output? (SDR / SDR manager choosing the next
  call from a list of tens of thousands of untouched accounts)
- What changes if the model is right? (which ~30 of 40,000 accounts get touched
  this week)
- What tells us it is working rather than being trusted by default? (conversion
  on touched accounts vs a held-out control drawn from the same score band — not
  "reps like it", not "the dashboard gets opened")

The last one is the part that the earlier failed effort at Cordilla almost
certainly lacked. If nobody held out a control group, there was never a way to
notice the scores going stale. That became my working hypothesis for the audit:
**the previous model did not degrade mysteriously, it was probably never
measured against a counterfactual, and something in the training setup made it
look better in testing than it could ever be in the field.**

So the audit is aimed at one question: is there a mechanism here that would make
this model look good on paper and disappoint in the field two quarters later?

## Entry 2 — Orientation prompt to Claude Code

**Prompt:** *"Tengo que armar un pequeño proyecto para un challenge de un rol de
'AI Transformation Analyst'. Toda la información al respecto está en una carpeta
llamada 'Dialpad Challenge' en el Desktop. Leela así empezamos a hacer algo"*

Came back with a correct summary of the four deliverables plus an unprompted
first pass at the data. Useful parts: it immediately noticed `snapshot_date`
spanning 2024–2026 in a file described as a snapshot, and flagged the 40%
missingness on `intent_score` as interacting badly with the pipeline's median
imputer. Both turned into real findings (steps 1 and 3 of the audit).

Where I pushed back: it initially reported in-sample AUC (0.759) without
labelling it as in-sample. The model was fit on all 1,200 rows, so that number
is a ceiling, not a performance estimate, and quoting it in a proposal would be
exactly the kind of thing that gets a model shipped and then quietly abandoned.
Corrected in the audit — see step 4, where the honest out-of-time number is
measured separately. Full note in Entry 6.

## Entry 3 — Step 1, data integrity (`audit/01_data_integrity.py`)

Checked the boring things first so I would know whether anything downstream was
worth reading: duplicate keys, train/score overlap, impossible values, unseen
categorical levels, missingness, time span.

Mostly clean, which is itself worth stating — the trap is not a corrupted CSV:

- No duplicate `account_id`, no duplicated feature rows, **zero overlap** between
  the training file and the scoring batch.
- No negative values; no rows with `trial_active_users > 0` while
  `trial_started == 0` (the obvious internal-consistency trap is not the trap).
- No categorical levels in the scoring batch that the encoder never saw.
- `intent_score` missing on 40.2% of training rows and 38.7% of scoring rows —
  consistent coverage, so at least the batch is not unusual on that axis.

Two things that are not clean:

1. **`snapshot_date` is not a model input.** Confirmed against the fitted
   `ColumnTransformer`, not just the README prose. The model cannot tell a
   one-day-old account from a 675-day-old one. The scoring batch contains
   snapshots as old as 2024-09-25.
2. **The conversion rate is not stable across the file's two-year span** — 4.0%
   in 2024Q4, ~8.0% through mid-2025, then 3.2% in 2026Q2. Pooling all of it
   trains the model on an average of regimes.

That 2026Q2 collapse is the thread I pulled next.

## Entry 4 — Step 2, the censored labels (`audit/02_label_maturity.py`)

**Hypothesis going in:** the 2026Q2 conversion collapse is not a market
downturn, it is the label window failing to close.

**Confirmed.** 101 rows (8.4% of the file) have a `snapshot_date` less than 90
days before 2026-08-01. The target is "converted within 90 days of snapshot", so
those rows have not had their full window. Every single one is recorded as 0.
Zero conversions among 101 rows, against a 7.1% rate on mature rows. That is not
a market signal, it is censoring written down as a negative.

Numbers I would stand behind:
- Base rate is understated by 8.4% relative (6.50% file-wide vs 7.10% mature).
- ~7 conversions are probably sitting in the file as zeros.
- The censoring is *graded*, not binary — a 5-day-old row has had 5% of its
  window, an 85-day-old row 94%.

**The part I had to check rather than assume:** whether the censored rows are a
random slice. They are not, but the skew is more specific than I first wrote.
Claude Code's first draft of the finding said the censored rows "carry
systematically more engagement". The actual ratios are MQLs +33% and web
touchpoints +11%, but `sales_contacts_90d` is 21% *lower* and `employee_count`
8% lower. So "more engagement" was wrong as a blanket claim. The accurate
version — which is a better finding anyway — is that censored rows look
**marketing-warm and sales-untouched**, because nobody has worked them yet. That
is exactly the profile of an account a rep should be calling, and the file
teaches the model to mark it down. I rewrote the finding in the script.

**Dead end I want to record:** I looked for censoring concentrated in a
particular `account_type` or `industry` (Manufacturing is 13.3% censored vs 5.0%
for Retail). With 10–28 rows per cell that spread is within noise, so I did not
build anything on it.

## Entry 5 — Step 3, intent coverage (`audit/03_intent_coverage.py`)

**Hypothesis:** 40% missingness plus a median imputer means the pipeline is
telling the model "average" where the truth is "unknown".

**Confirmed, with a qualifier that cost me a finding.**

- Coverage itself predicts the outcome: 8.22% conversion when the vendor has
  data, 3.94% when it does not — a 2.08x gap.
- The imputer fills 25.3 (the exact median), so an uncovered account is
  presented as average-intent rather than unknown.
- Net effect: uncovered accounts are scored **1.41x** their true rate, covered
  accounts **0.89x** theirs. Roughly 40% of any batch over-scored, 60%
  under-scored, driven entirely by third-party coverage.

**The qualifier.** I expected this to poison the top of the list, and checked
before claiming it. It does not: the top decile is only 10.8% uncovered against
40.2% file-wide, because a high score mostly requires a high *observed* intent
value and only covered accounts can have one. So the imputation artefact lives
in the **middle band**, not the top. I added that as an explicit counter-finding
in 3.4 rather than quietly dropping it — it happens to converge with step 5's
conclusion, that the top decile is the only trustworthy part.

**Discrepancy worth naming:** the brief states intent data "skews toward larger
accounts". In this file coverage is flat across employee-count deciles (53–66%,
no trend). The documented data-generating story and the file I was handed do not
agree. I am going with the file.

## Entry 6 — Step 4, my hypothesis fails (`audit/04_split_experiment.py`)

**Hypothesis under test:** the earlier effort died because it was validated with
a random split, which hides the censoring bias, and production then looked like
the censored slice.

**Result: wrong, and I am leaving the disproof in the repo.**

| protocol | AUC | top-10% lift |
|---|---|---|
| shipped model, in-sample | 0.759 | 4.10x |
| A: random 70/30, 25 repeats | 0.551 | 1.09x |
| B: rolling-origin out-of-time, 4 folds | 0.568 | 1.35x |
| C: rolling-origin, censored rows dropped from test | 0.577 | 1.75x |

Random split gives 0.551, out-of-time gives 0.568. The out-of-time number is
*higher*. There is no protocol effect to find. Censoring is a real defect but it
is not what would have killed the earlier launch.

**What is actually there** is much more mundane: the gap is between in-sample
(0.759) and *any* honest estimate (~0.57). Whoever got excited about this model
was almost certainly quoting a number measured on rows the model had already
seen. That fits the folklore better than my story did.

Note on method: this required fitting spec-identical clones
(`sklearn.base.clone`, nothing tuned). `model/model.pkl` is never refitted — the
gap between evaluation protocols is not a property of a fitted object, it can
only be measured by refitting. Declared here and in the proposal.

## Entry 7 — Step 5, the number that decides it (`audit/05_generalization.py`)

Three things, in order.

**Is it overfitting?** On identical fits, train AUC 0.778 vs test AUC 0.587 — a
gap of +0.19 on a model that is only 40 trees at depth 2. This is a sample-size
problem (1,200 rows, 78 positives, 9 features), not a hyperparameter problem.
Tuning will not fix it.

**Is there any signal at all?** Yes. Repeated 5-fold CV AUC is 0.567 (sd 0.072)
against a permutation null of 0.496, p < 0.05 over 20 label shuffles. I want to
be fair to whoever built this: it is not a model fitted to noise. But 16% of
individual folds still land at or below 0.50.

**Does it beat the dumbest alternative?** This is the one that matters, and the
answer is no. Pooled out-of-fold over all 1,200 rows, 20 repeats:

| ranker | top 5% | top 10% | top 20% |
|---|---|---|---|
| **model.pkl (out-of-fold)** | **0.90x** | **1.12x** | **1.24x** |
| sort by `sales_contacts_90d` | 1.85x | 1.88x | 1.59x |
| sort by `web_touchpoints_90d` | 1.79x | 1.83x | 1.33x |
| sort by `intent_score` | 2.05x | 1.54x | 1.41x |

In the top 120 of 1,200 accounts: sorting by one column finds **14.7**
conversions, the model finds **8.7**, random finds **7.8**. The model loses to
the single-column sort in **0 of 20** repeats.

**Implementation detail that mattered.** My first version broke ties by
dataframe order. `sales_contacts_90d` is a small integer with huge tie groups,
so that silently invented signal in the baselines. Switched to random
tie-breaking (`np.lexsort` with a random key). The baselines got *weaker* and
still won.

## Entry 8 — Step 6, the objection I expected the panel to raise (`audit/06_cold_population.py`)

**The objection:** `sales_contacts_90d` is not a fair baseline. Sales contacts
exist *because* a rep already decided the account was worth calling. It records
human judgement already applied. And in the scenario — tens of thousands of
untouched accounts — it is zero for everyone, so it cannot rank anything.

The objection is correct. So I re-ran everything restricted to the 487 cold
accounts (`sales_contacts_90d == 0`, 23 conversions, base rate 4.72%), dropping
that column from the baselines.

**The finding got stronger, not weaker:**

- Model out-of-fold AUC on cold accounts: **0.472**, bootstrap CI [0.30, 0.53].
  At or below chance.
- Model top-10% lift: **0.58x** — the model's top 49 cold accounts convert
  *below* the base rate.
- `web_touchpoints_90d` alone: **2.83x**, CI [1.05, 4.71]. Beats the model in
  20 of 20 repeats.

**Why.** I measured rather than assumed. Permutation importance on the shipped
model puts `sales_contacts_90d` at **29.8%** of total positive importance, and
the cold and touched populations are identical on every other feature (all
ratios 0.95–1.05). So ~30% of what the model knows is a record of prior rep
attention, which is unavailable exactly where the VP wants help. The model is
partly answering *"who has sales already engaged?"* when the question is *"who
should they engage next?"*

**What I will not claim.** 23 conversions is thin. I cannot prove the model is
worse than random — only that it is not distinguishable from random while a
single existing column is. I am comfortable deciding on that asymmetry because
the burden of proof sits with the model, not the status quo, but I will say it
that way in the room rather than overselling 0.58x.

**Where this leaves the build.** The serving step cannot be "surface the
model's top accounts" — the audit just showed that is worse than a sort. It has
to be built so the model is one replaceable input, measured against a live
baseline, with a holdout. That is what `serving/` now has to do.
