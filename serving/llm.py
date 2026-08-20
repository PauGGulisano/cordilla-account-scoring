"""The AI-assisted step: turn a cohort's evidence pattern into a testable play.

WHAT THE LLM IS FOR, AND WHAT IT IS NOT FOR
-------------------------------------------
It is not writing per-account copy. It receives no account ids, no company
names, and no rows -- only the aggregate profile dict from
`cohorts.cohort_profile()`. That is a deliberate constraint: an LLM handed
account rows will confidently invent facts about specific companies, and one
hallucinated detail in front of a rep costs more trust than the whole worklist
earns. Keeping it at cohort level means the worst case is a weak hypothesis
about a pattern, which a rep can argue with, rather than a false claim about a
named company, which a rep can only be embarrassed by.

The job it does do is genuinely hard to script: reading a statistical pattern
and articulating (a) why these accounts might be in market, (b) an opening that
matches that reason, and critically (c) **what would prove the hypothesis
wrong**. That third field is the one that matters. Every cohort ships with a
disqualifier, so a rep can kill a bad account in thirty seconds instead of
grinding through it, and so we find out we were wrong quickly rather than two
quarters later.

RUNNING IT
----------
Set ANTHROPIC_API_KEY and the real call fires. With no key it falls back to a
deterministic stub built from the same inputs, so the pipeline runs end to end
offline. The take-home explicitly judges these the same; the prompt below is
the actual artefact.
"""
from __future__ import annotations

import json
import os


MODEL = "claude-sonnet-4-5"
MAX_TOKENS = 1200

SYSTEM_PROMPT = """\
You are helping an SDR manager at a B2B workflow software company plan one \
week of outbound. You will be given aggregate statistics for a cohort of \
accounts that share an evidence pattern. You will NOT be given individual \
accounts.

Rules:
- Reason only from the statistics provided. Never invent a company, a person, \
a product detail, or an event.
- If the evidence is weak, say so plainly. A cohort that does not deserve a \
call is a useful answer.
- The disqualifier is the most important field. It must be something a rep can \
check in under a minute, and it must be capable of being true.
- Write for someone about to pick up a phone. No marketing register.

Return a single JSON object, no prose around it, with exactly these keys:
  "hypothesis"    - 1-2 sentences: why these accounts may be in market now.
  "opening_angle" - 1-2 sentences: the angle to open on, given that reason.
  "disqualify_if" - one concrete, checkable condition that kills the account.
  "confidence"    - "high" | "medium" | "low", judged on the evidence given.
  "caveat"        - 1 sentence on what this cohort's evidence does NOT tell you.
"""

USER_TEMPLATE = """\
Cohort: {label}
Accounts in cohort: {n_accounts}

What defines this cohort:
{evidence}

Aggregate profile:
- Median snapshot age: {median_snapshot_age_days} days ({pct_fresh}% are under 90 days old)
- Account type mix: {account_type_mix}
- Top industries: {top_industries}
- Median employee count: {median_employee_count}
- Median web touchpoints in window: {median_web_touchpoints}
- Third-party intent coverage: {pct_with_intent_data}% of the cohort
- Median intent score where present: {median_intent_when_present}
- Median MQLs in window: {median_mql_90d}

Context you must factor in:
- Historical conversion is well under 1% for genuinely cold accounts and low \
single digits for anything with recent engagement. A cohort converting at 8% \
would be exceptional. Calibrate your confidence to that reality.
- Every activity count above is measured over the 90 days BEFORE that account's \
snapshot date, not the last 90 days from today. Where the median snapshot age \
is high, this evidence describes the past and may no longer hold.
- An account scoring model exists but audit found it performs at chance on cold \
accounts, so no score is given to you here. Do not assume the accounts were \
ranked by quality.
"""


def build_prompt(profile: dict) -> tuple[str, str]:
    """Return (system, user). Exposed separately so the prompt is inspectable."""
    return SYSTEM_PROMPT, USER_TEMPLATE.format(**profile)


def _stub(profile: dict) -> dict:
    """Deterministic offline stand-in.

    Written from the same inputs the prompt gets, so the pipeline's shape and
    output are identical with or without a key. It is intentionally flat and
    formulaic -- the point of the real call is the judgement in the hypothesis
    and the disqualifier, which is exactly what a template cannot supply.
    """
    stale = profile["pct_fresh"] < 50
    plays = {
        "A_active_evaluation": (
            "Someone inside the account is using the product without a "
            "commercial conversation having happened. The evaluation is real "
            "but unowned.",
            "Ask what they are trying to get working, not whether they want a "
            "demo. They have already seen the product.",
            "The active users are all from one email domain unrelated to the "
            "account, or the trial has had no session in the last 30 days.",
        ),
        "B_stalled_trial": (
            "Intent was high enough to sign up and something blocked it before "
            "first use. The blocker is usually setup, procurement or a missing "
            "integration, not price.",
            "Open on the blocker directly. Reference the signup, ask what got "
            "in the way, offer to remove it.",
            "The trial signup was a personal or throwaway email address, or the "
            "account already evaluated and formally chose a competitor.",
        ),
        "C_self_directed_research": (
            "Sustained first-party web activity with no trial and no rep "
            "contact. Someone is researching the category and has not raised "
            "their hand.",
            "Lead with the specific problem the researched pages address. Do "
            "not reference the browsing itself.",
            "Touchpoints are concentrated on careers or press pages, or trace "
            "to an existing customer's employees.",
        ),
        "D_vendor_intent_only": (
            "A third-party vendor reports in-market signal with nothing "
            "first-party to corroborate it. This is the weakest cohort here and "
            "should be treated as a hypothesis about the data, not the account.",
            "Treat as research, not outreach. Verify there is a real initiative "
            "before spending a call on it.",
            "No first-party activity of any kind appears within 14 days of "
            "the vendor's intent spike.",
        ),
    }
    hypothesis, angle, disqualify = plays[profile["cohort"]]
    confidence = {"A_active_evaluation": "high", "B_stalled_trial": "medium",
                  "C_self_directed_research": "medium",
                  "D_vendor_intent_only": "low"}[profile["cohort"]]
    if stale:
        # Every cohort in this batch is majority-stale, so a flat downgrade to
        # "low" would erase the distinction between them entirely. Drop one
        # step instead: still honest about the staleness, still ranks the
        # cohorts against each other.
        confidence = {"high": "medium", "medium": "low", "low": "low"}[confidence]
    return {
        "hypothesis": hypothesis,
        "opening_angle": angle,
        "disqualify_if": disqualify,
        "confidence": confidence,
        "caveat": (
            f"Evidence is a 90-day window ending at a snapshot now "
            f"{profile['median_snapshot_age_days']} days old; only "
            f"{profile['pct_fresh']}% of this cohort is under 90 days, so treat "
            f"the activity as historical."
            if stale else
            f"Only {profile['pct_with_intent_data']}% of this cohort has "
            f"third-party intent coverage, so absence of intent data here is "
            f"not evidence of absence of intent."
        ),
        "_source": "stub",
    }


def write_cohort_play(profile: dict) -> dict:
    """Produce the play for one cohort. Real call if a key is present, else stub."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return _stub(profile)

    # ---- This is the spot where the real call happens. ----------------------
    # Input : the aggregate `profile` dict, rendered by build_prompt().
    # Output: the JSON object described in SYSTEM_PROMPT.
    try:
        import anthropic
        system, user = build_prompt(profile)
        resp = anthropic.Anthropic(api_key=api_key).messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = resp.content[0].text.strip()
        # The model is asked for bare JSON, but strip a fence if one appears.
        if text.startswith("```"):
            text = text.split("```")[1].removeprefix("json").strip()
        play = json.loads(text)
        play["_source"] = MODEL
        return play
    except Exception as exc:  # noqa: BLE001 -- a rough script; never block the worklist
        print(f"  [llm] call failed for {profile['cohort']} ({exc}); using stub")
        return _stub(profile)


def preview_prompt(profile: dict) -> str:
    """Print the exact prompt, so a reviewer can judge the design without a key."""
    system, user = build_prompt(profile)
    return f"----- SYSTEM -----\n{system}\n----- USER -----\n{user}"
