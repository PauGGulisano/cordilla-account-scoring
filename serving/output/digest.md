# Outbound worklist — week of 2026-08-01

Batch: 300 accounts scored. Capacity assumed: 60 calls.

## Before anything else: how much of this batch is actually current

| snapshot age | accounts | what the activity counts describe |
|---|---|---|
| under 90 days (fresh) | 82 | a window overlapping now |
| 91–180 days (aging) | 116 | last quarter, probably still directional |
| over 180 days (expired) | 102 | a window that closed months ago |

**102 of 300 accounts (34%) carry evidence that has expired.** Their `*_90d` counts are measured against a snapshot that is now 332 days old at the median. The model scores them anyway — `snapshot_date` is not one of its inputs, so it cannot tell them apart from fresh ones. They are routed to re-verification below, not to a rep.

## The week

### Active evaluation — 24 accounts, 17 on this week's list
*Confidence: **medium*** · evidence: Started a trial and has at least one active user. Product telemetry exists, which it does not for most accounts.

- **Why they might be in market.** Someone inside the account is using the product without a commercial conversation having happened. The evaluation is real but unowned.
- **Open on.** Ask what they are trying to get working, not whether they want a demo. They have already seen the product.
- **Drop it if.** The active users are all from one email domain unrelated to the account, or the trial has had no session in the last 30 days.
- **What this does not tell you.** Evidence is a 90-day window ending at a snapshot now 106 days old; only 41.7% of this cohort is under 90 days, so treat the activity as historical.
- Median snapshot age 106d · 42% fresh · 67% with intent coverage

### Stalled trial — 12 accounts, 7 on this week's list
*Confidence: **low*** · evidence: Started a trial and has zero active users. Something got far enough to sign up and then stopped.

- **Why they might be in market.** Intent was high enough to sign up and something blocked it before first use. The blocker is usually setup, procurement or a missing integration, not price.
- **Open on.** Open on the blocker directly. Reference the signup, ask what got in the way, offer to remove it.
- **Drop it if.** The trial signup was a personal or throwaway email address, or the account already evaluated and formally chose a competitor.
- **What this does not tell you.** Evidence is a 90-day window ending at a snapshot now 100 days old; only 33.3% of this cohort is under 90 days, so treat the activity as historical.
- Median snapshot age 100d · 33% fresh · 42% with intent coverage

### Self-directed research — 32 accounts, 26 on this week's list
*Confidence: **low*** · evidence: No trial, but 6+ web touchpoints in the window. On cold training accounts this band converts at 5.9-11.8% against a 4.7% base rate -- the strongest signal that survived the audit.

- **Why they might be in market.** Sustained first-party web activity with no trial and no rep contact. Someone is researching the category and has not raised their hand.
- **Open on.** Lead with the specific problem the researched pages address. Do not reference the browsing itself.
- **Drop it if.** Touchpoints are concentrated on careers or press pages, or trace to an existing customer's employees.
- **What this does not tell you.** Evidence is a 90-day window ending at a snapshot now 93 days old; only 40.6% of this cohort is under 90 days, so treat the activity as historical.
- Median snapshot age 93d · 41% fresh · 56% with intent coverage

### Vendor intent only — 17 accounts, 10 on this week's list
*Confidence: **low*** · evidence: No trial, low web activity, but third-party intent score >= 40.0. Signal comes entirely from a vendor, with nothing observed first-party to corroborate it.

- **Why they might be in market.** A third-party vendor reports in-market signal with nothing first-party to corroborate it. This is the weakest cohort here and should be treated as a hypothesis about the data, not the account.
- **Open on.** Treat as research, not outreach. Verify there is a real initiative before spending a call on it.
- **Drop it if.** No first-party activity of any kind appears within 14 days of the vendor's intent spike.
- **What this does not tell you.** Evidence is a 90-day window ending at a snapshot now 93 days old; only 47.1% of this cohort is under 90 days, so treat the activity as historical.
- Median snapshot age 93d · 47% fresh · 100% with intent coverage

## Not called this week, and why

- **Evidence expired** — 102 accounts. Snapshot older than 180 days: the evidence describes a state that may not exist. These are a data problem, not a calling problem — they go back to enrichment for a refreshed pull before anyone spends a dial on them.
- **No usable evidence** — 113 accounts. No trial, low web activity, no strong vendor intent. There is nothing here to build a call around. Calling them anyway is how reps learn to ignore the list.

## The measurement

| arm | accounts | worked? | ranked by |
|---|---|---|---|
| `champion_web_touchpoints` | 30 | yes | `web_touchpoints_90d` (audit step 6 winner) |
| `challenger_model` | 30 | yes | `model.pkl` predicted probability |
| `holdout` | 13 | **no** | random from the same eligible pool |

In 90 days, compare conversion across the three arms. Champion vs challenger answers *is the model worth anything?* Both vs holdout answers the question nobody asked last time: *is any of this beating leaving the accounts alone?*

**Do not over-read week one.** At 30 accounts per arm and a ~4.7% base rate, each arm expects 1.4 conversions. Detecting a 1.7x difference at 80% power needs ~861 accounts per arm, so this design takes roughly 29 weeks of accumulation to resolve. That is not a flaw in the design, it is the size of the question. Anyone who claims a verdict in week three is doing what was done last time.

## Where the model landed

Scored all 300 accounts, range 0.038–0.209 (median 0.054). Overlap between the two arms' top picks is reported in `experiment_arms.csv`.

The scores are deliberately not shown to reps. Audit step 5 found them miscalibrated and step 6 found them at chance on cold accounts; a number on a screen gets trusted regardless of a footnote saying not to. The model earns its way onto the screen by winning the challenger arm, or it does not go on the screen.
