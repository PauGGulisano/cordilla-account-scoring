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

## Entry 9 — Building `serving/`, and what the audit forced

The plan before the audit was "cohorts built from the model's top decile, plus a
holdout." Steps 5 and 6 killed that: you cannot build cohorts from a ranking
that loses to a sort. So the design changed shape.

**What I asked Claude Code:** *"La auditoría dice 'no embarcar el ranking del
modelo'. ¿Cómo querés que serving/ trate al modelo?"* — I worked through three
options (model as measured challenger / model excluded entirely / ensemble with
the baseline) and took the challenger route. The ensemble option was tempting
and I rejected it: combining the score with baseline signals is building a new
model, which the brief explicitly rules out.

**The thing I found while building, not while auditing.** Setting cohort
thresholds meant looking at the scoring batch directly, and the snapshot ages
are severe: median 121 days, 42 accounts over a year old, only 8 under 30 days.
The `*_90d` columns are windows measured backwards from each account's *own*
snapshot. So for **102 of 300 accounts (34%)** those counts describe a 90-day
window that closed months ago — median 332 days. "5 web touchpoints" on a
400-day-old snapshot does not mean anyone is on the site now.

The model cannot see any of this, because `snapshot_date` is not one of its
inputs (audit step 1). This became the first gate in the serving design and,
honestly, it is the finding I would lead with in front of a VP: a third of the
list is not a prioritisation problem, it is expired data.

**Design decisions worth defending:**

- *Cohorts by evidence pattern, not score band.* Rule-based, not clustered, so a
  rep can hear the rule and tell me it is wrong. That feedback channel is what
  the previous effort never had.
- *The LLM gets aggregate stats only* — no rows, no ids, no company names. An
  LLM handed account rows invents facts about named companies, and one
  hallucinated detail in front of a rep costs more trust than the list earns.
  Worst case at cohort level is a weak hypothesis someone can argue with.
- *Every cohort ships a disqualifier.* One checkable condition that kills the
  account in under a minute. This is the part I would defend hardest.
- *Randomise the pools, then rank inside each.* My first version ranked first
  and split after, which puts the same accounts in both arms and leaves nothing
  to compare. Caught it while writing `assign_arms()`.

**The power calculation, which I did not expect to be so bleak.** At 30 accounts
per arm and a 4.7% base rate, each arm expects 1.4 conversions. Detecting a 1.7x
difference at 80% power needs ~861 accounts per arm — about **29 weeks** of
accumulation. I put it in the digest deliberately. The failure mode last time
was someone reading a verdict into an early number, and the honest answer to
"will this settle it by the QBR?" is no.

**Small correction to my own stub.** First version downgraded every cohort's
confidence to "low" whenever the cohort was majority-stale. Since every cohort
in this batch is majority-stale, that flattened all four to "low" and destroyed
the distinction. Changed to a one-step downgrade — still honest, still ranks
them.

---

## Entry 10 — Base material for the presentation

*(Written mid-session, before the model-internals work in Entry 11. Superseded
by Entry 12, which is the actual last entry and folds this in — kept here
rather than deleted because the brief asks for real working history, not a
cleaned-up final state.)*

Not the presentation. The numbers, claims and assumptions I would stand behind
in the room, in one place.

### The one-sentence version

Cordilla has a model nobody vouches for; it has real but weak signal, it is at
chance on exactly the accounts it would be used for, a single existing column
beats it, and the reason the last effort died is that nobody ever measured it
against a control — so what I am shipping is the measurement, with the model
inside it as a challenger.

### The five numbers

| claim | number | where |
|---|---|---|
| The advertised performance is in-sample | AUC **0.759** in-sample vs **0.567** honest (CV, sd 0.072) | audit 05 |
| It loses to one column | top-decile lift **1.12x** vs **1.88x** for `sales_contacts_90d`, 0/20 repeats won | audit 05 |
| On cold accounts it is at chance | AUC **0.472**, CI [0.30, 0.53]; lift **0.58x** vs **2.83x** for `web_touchpoints_90d` | audit 06 |
| ~30% of what it knows is prior rep attention | `sales_contacts_90d` = **29.8%** of permutation importance | audit 06 |
| A third of the live batch is expired | **102 of 300** accounts, median snapshot age **332 days** | serving |

The one for a non-technical room: **in the top 120 accounts, sorting by one
column finds 14.7 conversions, the model finds 8.7, picking at random finds
7.8.** No AUC required.

### Two data defects that are real but not the headline

- 101 training rows (8.4%) have an unclosed 90-day window, all recorded as
  non-converting. Understates the base rate by 8.4% relative.
- 40% of rows have no intent data; median imputation scores them 1.41x their
  true rate. Confined to the middle band, not the top decile.

### Where I was wrong

1. **The censoring/protocol hypothesis.** I predicted a random split would
   flatter the model versus out-of-time. It does not — 0.551 vs 0.568, the
   out-of-time number is higher. The real gap is in-sample vs *any* holdout.
   Kept in the repo at `audit/04_split_experiment.py`.
2. **Tie-breaking.** My first baseline comparison broke ties by dataframe order,
   which invented signal in the integer-valued columns. Fixed with random
   tie-breaking; the baselines got weaker and still won.

### Assumptions I am making

- "Today" is 2026-08-01 (given). All ages derive from it.
- Fitting spec-identical clones is auditing, not retraining. `model.pkl` is
  never refitted.
- The label means what its name says: converted within 90 days of snapshot.
  Finding 1 depends entirely on this.
- Cohort thresholds (6+ web touchpoints, intent ≥ 40) are calibrated from the
  training data's cold subset, not chosen for convenience — but they are
  defaults, not results.
- `sales_contacts_90d == 0` is my proxy for "untouched". Imperfect: it is a
  90-day window, so a long-lapsed account looks untouched.

### What I would say if the panel removes a data source

If the intent vendor disappears, very little changes — coverage is flat across
account size in this file, and `web_touchpoints_90d` (first-party, free) is the
stronger cold-account signal anyway at 2.83x versus 1.73x. If *web analytics*
disappears, the design loses its champion ranker and I would fall back to the
trial-state cohorts, which are small (36 accounts here) but the most
interpretable. If headcount is cut, the measurement survives and the LLM step is
the first thing I would drop — the cohorts and the holdout are the load-bearing
parts, the generated copy is not.

### The uncomfortable question I expect

*"You spent the exercise proving a model does not work. What did you actually
deliver?"* — A worklist that is better than what reps have today (evidence
cohorts with disqualifiers, an expired-data gate that removes a third of the
list), plus the first mechanism this org has had for finding out whether any of
it works. The last effort shipped a model and learned nothing for two quarters.
This ships a measurement and learns something in one.

## Entry 11 — Reading the model directly, not just testing it (`audit/00_model_anatomy.py`)

Everything up to Entry 10 tested the model from the outside: fit clones, compare
protocols, measure lift. I had not actually opened `model.pkl` and read what is
in it. At 40 trees and `max_depth=2` that is a small enough object to print in
full and read by hand, so I did.

**What I asked for:** *"quiero ver explícitamente el modelo para ver qué está
prediciendo y cómo."* Printed every tree, mapped the preprocessing exactly
(OneHotEncoder categories, the seven imputer fill values), and reconstructed one
account's score tree-by-tree against `predict_proba` to confirm I had the
mechanics right before drawing conclusions from them.

**What came out of it — the memorised band.** Trees 01 and 06 both isolate
`intent_score` in `(22.75, 24.25]` and assign it `+3.66`, the single largest
leaf value anywhere in the ensemble. That band holds **31 training rows, 7
conversions, 22.6%** against a 6.5% file base rate. Neighbouring intent values
(20–27, band excluded) convert at 7.1%. There is no mechanism by which
intent=23.6 should be worth 3x intent=24.8 — two of forty trees exist because
seven positive labels happened to sit close together.

This is the same overfitting Entry 7 already measured as a 0.19 train/test AUC
gap, but here it is legible without any statistics: you can point at the two
lines of the tree printout. I would lead with this in the room over the CV
numbers — it needs no explanation of what cross-validation is.

**What I checked next because it worried me.** The imputed fill for missing
`intent_score` is 25.3. I pulled every intent split threshold the ensemble
actually uses and it lands between 24.3 and 26.6 — one bin away from the
memorised band. The 40.2% of rows with no vendor coverage are one median shift
away from being routed straight into a rule fit to seven coincidental rows.
That reframes Entry 5's imputation finding: it is not just a calibration bias,
it is calibration bias sitting next to a known fragile spot.

**Non-monotonicity, checked rather than assumed.** Holding every other feature
at its median/mode and sweeping `intent_score`, p(intent=4) = 0.067 is *higher*
than p(intent=26) = 0.042, with 17 direction changes across the range. I went
back to the raw conversion-by-decile numbers before calling this a model
defect, and the underlying data is not monotonic either (1.4% / 13.0% / 2.9% /
11.1% across adjacent deciles, ~73 rows each). Being fair to whoever built
this: the model is not inventing noise, it is faithfully encoding decile-level
noise. But "faithfully encodes noise" is still a description of overfitting,
not of a usable ranking signal, and I said so plainly rather than softening it
because the noise had an origin.

**The top-10 by score, read as accounts rather than as an importance table.**
The model's own highest scorer is 1,030 employees, 5 sales contacts, **zero**
web touchpoints. Across the top 120: mean `sales_contacts_90d` 3.25 against a
file mean of 1.60, and untouched accounts under-represented almost 2x versus
the file. Entry 8 established this via permutation importance (30% of weight on
`sales_contacts_90d`); this is the same conclusion read directly off the
accounts the model likes best, which is a better thing to put in front of a
panel than an importance bar chart.

**Where this lands in the repo.** Added as `audit/00_model_anatomy.py` — step
zero, because it is about what the object *is* before step 1 asks whether the
data underneath it holds together. Findings from this script sharpen rather
than replace Entries 5–8; the numbers are consistent, this just makes them
readable without cross-validation as an intermediate step.

## Entry 12 — Final pass: base material for the presentation

This is the actual last entry. It supersedes Entry 10 — everything there is
folded in below, updated with what Entry 11 found by reading the model
directly, and with what changed in the final proposal edit.

**Before writing this, I ran the model myself rather than taking the audit
scripts' printed numbers on faith.** Loaded `model.pkl`, called
`predict_proba` on both CSVs independently, and spot-checked a handful of the
numbers quoted in the proposal (the 0.472 cold-account AUC, the 14.7/8.7/7.8
top-120 comparison) against the audit output before signing off on them. They
matched. I then read the full proposal end to end and made a wording pass —
mostly cutting the heavy em-dash punctuation the drafting had leaned on,
replacing it with periods, commas and colons — no factual or numerical
changes. Two of those edits broke grammar in the process (a missing
apostrophe in "it's a sample-size problem", and a subject-verb mismatch in
the Salesforce-outside paragraph where "confidence levels and disqualifiers
... protects the holdout" no longer agreed once the parenthetical dashes came
out); both are fixed in the committed version.

### The one-sentence version

Cordilla has a model nobody vouches for; it has real but weak signal, it is at
chance on exactly the accounts it would be used for, a single existing column
beats it, and the reason the last effort died is more likely that nobody ever
measured it against a control than any single data defect — so what I am
shipping is the measurement, with the model inside it as a challenger.

### The six numbers

| claim | number | where |
|---|---|---|
| The advertised performance is in-sample | AUC **0.759** in-sample vs **0.567** honest (CV, sd 0.072) | audit 05 |
| It loses to one column | top-decile lift **1.12x** vs **1.88x** for `sales_contacts_90d`, 0/20 repeats won | audit 05 |
| On cold accounts it is at chance | AUC **0.472**, CI [0.30, 0.53]; lift **0.58x** vs **2.83x** for `web_touchpoints_90d` | audit 06 |
| ~30% of what it knows is prior rep attention | `sales_contacts_90d` = **29.8%** of permutation importance | audit 06 |
| A third of the live batch is expired | **102 of 300** accounts, median snapshot age **332 days** | serving |
| Two trees are built on 7 coincidental rows | intent_score band **(22.75, 24.25]**, 31 rows, 22.6% conversion vs 6.5% base, largest leaf in the model | audit 00 |

The one for a non-technical room, still the strongest: **in the top 120
accounts, sorting by one column finds 14.7 conversions, the model finds 8.7,
picking at random finds 7.8.** No AUC required.

The one I'd show if someone wants to see it rather than be told: the actual
two lines of the tree printout from audit 00 —

    if intent_score <= 24.25
        then if intent_score <= 22.75  -> leaf: +0.42
                                   else -> leaf: +3.66

— next to the fact that the imputed value for missing intent (25.3) lands one
split away from that exact band. It needs no explanation of cross-validation
to land in a room that has never heard of it.

### Data defects, ranked by how much they matter

Reordered from Entry 10 now that the anatomy work is in. Not by how
interesting they are to find, but by how much they'd change what I'd tell the
VP to do:

1. **The model underperforms a sort, and on cold accounts is at chance.** This
   is the only finding that changes the ship/no-ship decision by itself.
2. **A third of the live batch has expired evidence the model can't see.**
   This changes the serving design, independent of whether the model is any
   good.
3. **Two trees memorised a 7-row coincidence, one imputation bin away from
   catching the other 40% of the file.** This explains why finding 1 is true
   in a way a panel can verify by reading two lines, but doesn't change the
   decision on its own.
4. **101 rows (8.4%) are censored labels; 40% of intent is imputed as
   average.** Real, and worth fixing in any v2, but neither moves the
   ship/no-ship call — I checked both against the top decile specifically to
   confirm they don't.

### Where I was wrong

1. **The censoring/protocol hypothesis.** I predicted a random split would
   flatter the model versus out-of-time. It does not — 0.551 vs 0.568, the
   out-of-time number is higher. The real gap is in-sample vs any holdout.
   Kept in the repo at `audit/04_split_experiment.py`.
2. **Tie-breaking.** My first baseline comparison broke ties by dataframe
   order, which invented signal in the integer-valued columns. Fixed with
   random tie-breaking; the baselines got weaker and still won.
3. **Not wrong, but worth recording as a check that held:** I expected the
   non-monotonic intent response (Entry 11) to be a pure model defect, and
   went back to the raw conversion-by-decile numbers before saying so. The
   underlying data is also non-monotonic on that feature — the model is
   faithfully encoding real decile-level noise, not inventing it. Doesn't
   change the verdict (faithfully encoding noise is still not a usable
   signal) but changes how I'd phrase the criticism in the room.

### Assumptions I am making

- "Today" is 2026-08-01 (given). All ages derive from it.
- Fitting spec-identical clones is auditing, not retraining. `model.pkl` is
  never refitted, anywhere, including in the anatomy work in audit 00.
- The label means what its name says: converted within 90 days of snapshot.
  Finding 1 depends entirely on this.
- Reading two trees' split thresholds as "memorisation" rather than
  legitimate signal is an interpretive judgment, not a statistical test — I'm
  leaning on the band being 1.5 points wide and built from 7 rows to make
  that case, not a p-value.
- Cohort thresholds (6+ web touchpoints, intent >= 40) are calibrated from
  the training data's cold subset, not chosen for convenience — but they are
  defaults, not results.
- `sales_contacts_90d == 0` is my proxy for "untouched". Imperfect: it is a
  90-day window, so a long-lapsed account looks untouched.

### What I would say if the panel removes a data source

If the intent vendor disappears, very little changes — coverage is flat across
account size in this file, and `web_touchpoints_90d` (first-party, free) is the
stronger cold-account signal anyway at 2.83x versus 1.73x. If web analytics
disappears, the design loses its champion ranker and I would fall back to the
trial-state cohorts, which are small (36 accounts here) but the most
interpretable. If headcount is cut, the measurement survives and the LLM step
is the first thing I would drop — the cohorts and the holdout are the
load-bearing parts, the generated copy is not.

### The uncomfortable question I expect

"You spent the exercise proving a model does not work. What did you actually
deliver?" — A worklist that is better than what reps have today (evidence
cohorts with disqualifiers, an expired-data gate that removes a third of the
list), plus the first mechanism this org has had for finding out whether any
of it works. The last effort shipped a model and learned nothing for two
quarters. This ships a measurement and learns something in one.

"Why should I believe an audit that spent this much effort proving a
negative?" — Because I didn't go looking for a negative. Entry 6 disproved my
own leading hypothesis. Entry 11 fully expected the memorised band to poison
the top decile the way the imputation bias does in the middle, checked, and it
doesn't — that's in the proposal as a stated limit, not smoothed over. The
audit found what it found; it didn't find what I predicted going in.
