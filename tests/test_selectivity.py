"""Unit tests for the selectivity gates.

These protect against spam-via-bug-in-code: a regression that lets the
bot submit 50 PRs in a day because the counter wasn't incremented, for
example, would be a real reputational hit. Tests run in local-state mode
(no AWS) via the in-memory shim in bot/state.py.
"""
from __future__ import annotations

import random
from datetime import date

import pytest

from bot.selectivity import (
    MAX_FIX_FILES,
    MAX_FIX_LINES,
    MAX_FOLLOWUPS_PER_DAY,
    MAX_FOLLOWUPS_PER_WEEK,
    MAX_ISSUE_FAILURES,
    MAX_OPEN_PRS_PER_REPO,
    MAX_PRS_PER_DAY,
    MAX_PRS_PER_REPO_PER_DAY,
    MAX_PRS_PER_WEEK,
    SUBMIT_DELAY_MAX_SECONDS,
    SUBMIT_DELAY_MIN_SECONDS,
    classifier_gate,
    daily_budget_gate,
    diff_size_gate,
    followup_budget_gate,
    gate_pre_fix,
    gate_pre_submit,
    gate_pre_triage,
    issue_attempt_gate,
    issue_freshness_gate,
    record_agent_failure,
    record_followup,
    record_submission,
    scope_gate,
    submit_delay_seconds,
)
from bot.state import State
from bot.types import Candidate, CandidateKind


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    # The in-memory state shim is a class-level dict; reset between tests.
    State._local_counters.clear()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Daily / weekly caps
# ---------------------------------------------------------------------------

def test_daily_gate_passes_when_fresh() -> None:
    s = State()
    assert daily_budget_gate(s, "owner/repo").passed


def test_daily_gate_trips_after_cap() -> None:
    s = State()
    for _ in range(MAX_PRS_PER_DAY):
        record_submission(s, f"owner/repo{_}")  # different repos so per-repo cap doesn't trip first
    r = daily_budget_gate(s, "owner/some-other-repo")
    assert not r.passed
    assert "daily cap" in r.reason.lower()


def test_per_repo_daily_cap() -> None:
    s = State()
    for _ in range(MAX_PRS_PER_REPO_PER_DAY):
        record_submission(s, "owner/repo")
    r = daily_budget_gate(s, "owner/repo")
    assert not r.passed
    # Either the per-repo daily cap or the open-PR cap trips first — both are
    # correct "stop submitting to this repo" signals.
    assert any(s in r.reason.lower() for s in ("per-repo daily cap", "open pr"))


def test_weekly_cap_even_across_repos() -> None:
    s = State()
    # Fill up to just under weekly cap with different repos so daily doesn't bite.
    # Daily cap is MAX_PRS_PER_DAY (<= weekly); we need to spread across days
    # to isolate the weekly check. Simulate by directly bumping counters.
    today = date.today()
    week_key = f"pr_count_week#{_isoweek(today)}"
    for _ in range(MAX_PRS_PER_WEEK):
        s.counter_inc(week_key)
    r = daily_budget_gate(s, "owner/new-repo")
    assert not r.passed
    assert "weekly cap" in r.reason.lower()


def _isoweek(d: date) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}W{w:02d}"


def test_open_pr_blocks_same_repo() -> None:
    s = State()
    for _ in range(MAX_OPEN_PRS_PER_REPO):
        s.counter_inc("open_pr#owner/repo")
    r = daily_budget_gate(s, "owner/repo")
    assert not r.passed
    assert "open pr" in r.reason.lower()


# ---------------------------------------------------------------------------
# Classifier / freshness / scope / diff-size
# ---------------------------------------------------------------------------

def _cand(**kw) -> Candidate:
    base = dict(
        repo="owner/r", kind=CandidateKind.ISSUE, summary="x", evidence="y",
    )
    base.update(kw)
    return Candidate(**base)


def test_classifier_gate_passes_above_threshold() -> None:
    assert classifier_gate(_cand(confidence=0.9)).passed


def test_classifier_gate_fails_below_threshold() -> None:
    r = classifier_gate(_cand(confidence=0.5))
    assert not r.passed and "confidence" in r.reason


def test_freshness_gate_advertised_label_always_passes() -> None:
    c = _cand(metadata={"labels": ["good first issue"], "comment_count": 0})
    assert issue_freshness_gate(c).passed


def test_freshness_gate_drops_zero_comment_plain_bug() -> None:
    c = _cand(metadata={"labels": ["bug"], "comment_count": 0})
    r = issue_freshness_gate(c)
    assert not r.passed


def test_freshness_gate_passes_for_non_issue_candidates() -> None:
    c = _cand(kind=CandidateKind.SEMGREP)
    assert issue_freshness_gate(c).passed


def test_scope_gate_rejects_broad() -> None:
    c = _cand(metadata={"scope": "multiple files across the codebase"})
    assert not scope_gate(c).passed


def test_scope_gate_rejects_high_risk() -> None:
    c = _cand(risk_level="high", metadata={"scope": "lib/foo.py"})
    assert not scope_gate(c).passed


def test_scope_gate_passes_narrow() -> None:
    c = _cand(risk_level="low", metadata={"scope": "lib/foo.py::format_args"})
    assert scope_gate(c).passed


FAT_DIFF = "\n".join(
    [f"diff --git a/f{i}.py b/f{i}.py" for i in range(MAX_FIX_FILES + 2)]
)


def test_diff_size_gate_rejects_too_many_files() -> None:
    assert not diff_size_gate(FAT_DIFF).passed


def test_diff_size_gate_rejects_too_many_lines() -> None:
    body = "diff --git a/f.py b/f.py\n" + "\n".join(
        "+" + "x" * 10 for _ in range(MAX_FIX_LINES + 1)
    )
    assert not diff_size_gate(body).passed


def test_diff_size_gate_passes_small() -> None:
    body = "diff --git a/f.py b/f.py\n+a\n-b\n"
    assert diff_size_gate(body).passed


# ---------------------------------------------------------------------------
# Composite gates (the things the pipeline actually calls)
# ---------------------------------------------------------------------------

def test_gate_pre_triage_chain() -> None:
    s = State()
    ok = _cand(
        confidence=0.9,
        metadata={"labels": ["good first issue"], "comment_count": 5},
    )
    assert gate_pre_triage(s, ok).passed

    low_conf = _cand(
        confidence=0.4,
        metadata={"labels": ["good first issue"], "comment_count": 5},
    )
    assert not gate_pre_triage(s, low_conf).passed


def test_gate_pre_fix_chain() -> None:
    s = State()
    ok = _cand(confidence=0.9, risk_level="low", metadata={"scope": "lib/foo.py"})
    assert gate_pre_fix(s, ok).passed

    broad = _cand(confidence=0.9, metadata={"scope": "refactor across modules"})
    assert not gate_pre_fix(s, broad).passed


def test_gate_pre_submit_rejects_big_diff() -> None:
    assert not gate_pre_submit(FAT_DIFF).passed


# ---------------------------------------------------------------------------
# Submit-delay jitter
# ---------------------------------------------------------------------------

def test_submit_delay_bounds() -> None:
    r = random.Random(42)
    vals = [submit_delay_seconds(rng=r) for _ in range(200)]
    assert all(SUBMIT_DELAY_MIN_SECONDS <= v <= SUBMIT_DELAY_MAX_SECONDS for v in vals)
    # Distribution should actually span the range, not collapse to a point.
    assert max(vals) - min(vals) > (SUBMIT_DELAY_MAX_SECONDS - SUBMIT_DELAY_MIN_SECONDS) * 0.5


def test_followup_budget_gate_passes_when_fresh() -> None:
    s = State()
    assert followup_budget_gate(s).passed


def test_followup_budget_gate_trips_daily() -> None:
    s = State()
    for i in range(MAX_FOLLOWUPS_PER_DAY):
        record_followup(s, f"owner/repo{i}")
    r = followup_budget_gate(s)
    assert not r.passed
    assert "followup" in r.reason.lower() and "day" in r.reason.lower()


def test_followup_budget_gate_trips_weekly() -> None:
    s = State()
    week_key = f"followup_count_week#{_isoweek(date.today())}"
    for _ in range(MAX_FOLLOWUPS_PER_WEEK):
        s.counter_inc(week_key)
    r = followup_budget_gate(s)
    assert not r.passed
    assert "week" in r.reason.lower()


def test_followup_cap_independent_of_new_pr_cap() -> None:
    """Exhausting new-PR caps must not block follow-ups, and vice-versa."""
    s = State()
    for i in range(MAX_PRS_PER_DAY):
        record_submission(s, f"owner/repo{i}")
    assert not daily_budget_gate(s, "owner/repo").passed
    assert followup_budget_gate(s).passed

    State._local_counters.clear()  # type: ignore[attr-defined]
    s2 = State()
    for i in range(MAX_FOLLOWUPS_PER_DAY):
        record_followup(s2, f"owner/repo{i}")
    assert not followup_budget_gate(s2).passed
    assert daily_budget_gate(s2, "owner/repo-new").passed


def test_record_followup_does_not_touch_new_pr_counters() -> None:
    s = State()
    from datetime import date as _date
    d = _date(2026, 4, 22)
    record_followup(s, "owner/repo", today=d)
    assert s.counter_get(f"followup_count_day#{d.isoformat()}") == 1
    assert s.counter_get(f"pr_count_day#{d.isoformat()}") == 0
    assert s.counter_get(f"open_pr#owner/repo") == 0


def test_record_submission_increments_all_buckets() -> None:
    s = State()
    from datetime import date as _date
    d = _date(2026, 4, 22)
    record_submission(s, "owner/repo", today=d)
    assert s.counter_get(f"pr_count_day#{d.isoformat()}") == 1
    assert s.counter_get(f"pr_count_week#{_isoweek(d)}") == 1
    assert s.counter_get(f"pr_count_day#{d.isoformat()}#owner/repo") == 1
    assert s.counter_get(f"pr_count_week#{_isoweek(d)}#owner/repo") == 1
    assert s.counter_get("open_pr#owner/repo") == 1


# ---------------------------------------------------------------------------
# Per-issue attempt gate
# ---------------------------------------------------------------------------

def test_issue_attempt_gate_passes_when_fresh() -> None:
    s = State()
    assert issue_attempt_gate(s, "owner/repo", "42").passed


def test_issue_attempt_gate_trips_after_max_failures() -> None:
    s = State()
    for _ in range(MAX_ISSUE_FAILURES):
        record_agent_failure(s, "owner/repo", "42")
    r = issue_attempt_gate(s, "owner/repo", "42")
    assert not r.passed
    assert "42" in r.reason and "failure" in r.reason.lower()


def test_issue_attempt_gate_different_issues_independent() -> None:
    s = State()
    for _ in range(MAX_ISSUE_FAILURES):
        record_agent_failure(s, "owner/repo", "42")
    assert not issue_attempt_gate(s, "owner/repo", "42").passed
    assert issue_attempt_gate(s, "owner/repo", "99").passed


def test_record_agent_failure_increments_counter() -> None:
    s = State()
    assert s.counter_get("agent_failure#owner/repo#42") == 0
    record_agent_failure(s, "owner/repo", "42")
    assert s.counter_get("agent_failure#owner/repo#42") == 1
    record_agent_failure(s, "owner/repo", "42")
    assert s.counter_get("agent_failure#owner/repo#42") == 2
