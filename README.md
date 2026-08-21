# Cordilla Systems — account scoring audit & AI-assisted serving

Response to the AI Transformation Analyst take-home. The short version:

> The model has real but weak signal (honest AUC 0.567, not the 0.759 it looks
> like in-sample). On cold, untouched accounts — the population it would
> actually be pointed at — it performs **at chance**, and sorting by a single
> column already in Salesforce beats it in 20 of 20 repeats. **I would not ship
> its scores.** What I would ship is in `serving/`: a weekly cohort worklist
> that runs the model as a measured challenger instead of a source of truth.

Start with **[PROPOSAL.md](PROPOSAL.md)**. **[RESEARCH-LOG.md](RESEARCH-LOG.md)**
is the working log, including the two places I was wrong and corrected myself.

## Setup

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Python 3.11+. Developed against the pinned versions in `requirements.txt`;
`model.pkl` was pickled with scikit-learn 1.5.2 and also loads under 1.5.1 with
an `InconsistentVersionWarning`.

## Running it

Each audit script is standalone and prints what it checked, what it found, and
the numbers behind it. Findings are greppable — they are prefixed `>> FINDING:`.

    cd audit
    python 00_model_anatomy.py      # every tree, printed -- a memorised band, in plain sight
    python 01_data_integrity.py     # schema, keys, ranges, time span
    python 02_label_maturity.py     # 8.4% of labels have an open 90-day window
    python 03_intent_coverage.py    # 40% missing intent + what median imputation does
    python 04_split_experiment.py   # random vs out-of-time protocols (my hypothesis fails here)
    python 05_generalization.py     # the honest number, and the single-column baselines
    python 06_cold_population.py    # cold accounts only — where the model is at chance

Steps 4–6 take a minute or two; they fit several hundred small models.

The serving step:

    python serving/build_worklist.py                # writes serving/output/
    python serving/build_worklist.py --show-prompt  # the exact LLM prompt
    python serving/build_worklist.py --capacity 40  # different weekly capacity

Sample output is committed at
**[serving/output/digest.md](serving/output/digest.md)**, so you can read the
result without running anything.

## The AI-assisted step

`serving/llm.py` sends **aggregate cohort statistics only** — no account rows,
no ids, no company names — and gets back a hypothesis, an opening angle, a
disqualifier, a confidence level and a caveat per cohort. Set `ANTHROPIC_API_KEY`
and the real call fires; without a key it falls back to a deterministic stub so
the pipeline runs end to end offline. **The committed output was produced by the
stub** (marked `"_source": "stub"` in `cohort_plays.json`) — the take-home says a
documented plug-in point is judged the same as a live call, and the prompt in
`llm.py` is the actual artefact either way.

## Two notes on method

**I did not retrain the model.** `model/model.pkl` is loaded and scored as-is
everywhere. Audit steps 4–6 fit *spec-identical clones* (`sklearn.base.clone`,
no tuning, no feature changes) solely to obtain out-of-sample estimates. The
in-sample/out-of-sample gap is not a property of a fitted object; it can only be
measured by refitting. Flagged here, in the scripts, and in the proposal.

**"Today" is 2026-08-01**, per the brief, never the system clock. It is defined
once in `audit/_common.py` and imported everywhere.

## Layout

    audit/            six audit scripts + _common.py (loaders, TODAY, feature list)
    serving/          cohorts.py, llm.py, build_worklist.py, output/
    PROPOSAL.md       the four required sections
    RESEARCH-LOG.md   working log, kept as I went
    data/, model/     provided, unmodified
