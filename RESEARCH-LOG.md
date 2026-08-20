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
