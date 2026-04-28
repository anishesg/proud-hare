"""Selectivity gates.

Gates, in order of cost (cheapest first):

    1. RepoCooldown         - skip repos under cooldown from recent rejections
    2. DailyBudget          - hard cap on PRs submitted per day / per repo
    3. ClassifierGate       - Nova Micro confidence threshold (default 0.75)
    4. IssueFreshnessGate   - issue updated within last 60 days
    5. CompetitionGate      - skip issues with existing open PRs
    6. ScopeGate            - skip if the referenced code spans too many files
    7. DiffSizeGate         - after fix generation, reject patches > N lines
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date

import httpx

from bot.types import Candidate, CandidateKind

MIN_CLASSIFIER_CONFIDENCE = 0.50
# New-PR caps: applied only when opening a brand-new PR (not when pushing
# follow-up commits to an existing PR branch).
MAX_PRS_PER_DAY = 18
MAX_PRS_PER_WEEK = 60
MAX_PRS_PER_REPO_PER_DAY = 2
MAX_PRS_PER_REPO_PER_WEEK = 4
MAX_OPEN_PRS_PER_REPO = 2
# Follow-up caps: applied when a Fargate follow-up task is launched to push
# review-feedback / CI-fix commits to an existing PR. Separate from new-PR caps
# because follow-ups are responding to human signal and should be much less
# throttled than speculative new submissions.
MAX_FOLLOWUPS_PER_DAY = 50
MAX_FOLLOWUPS_PER_WEEK = 200
MAX_ISSUE_FAILURES = 3
MAX_FIX_FILES = 4
MAX_FIX_LINES = 200
MAX_SCOPE_FILES_HINT = 5
SUBMIT_DELAY_MIN_SECONDS = 1 * 60
SUBMIT_DELAY_MAX_SECONDS = 5 * 60
ADVERTISED = {"good first issue", "help wanted", "up for grabs", "contributor-friendly"}


@dataclass
class GateResult:
    passed: bool
    reason: str = ""


# --- Gate 0: repo cooldown ------------------------------------------------

def repo_cooldown_gate(state, repo: str) -> GateResult:
    if state.is_cooling_down(repo):
        return GateResult(False, f"{repo} is in cooldown after recent rejection")
    return GateResult(True)


# --- Gate 1: daily budget -------------------------------------------------

def _iso_week(today: date) -> str:
    y, w, _ = today.isocalendar()
    return f"{y}W{w:02d}"


def daily_budget_gate(state, repo: str, today: date | None = None) -> GateResult:
    today = today or date.today()
    day = today.isoformat()
    week = _iso_week(today)

    if state.counter_get(f"open_pr#{repo}") >= MAX_OPEN_PRS_PER_REPO:
        return GateResult(False, f"already have {MAX_OPEN_PRS_PER_REPO} open PRs in {repo}")

    if state.counter_get(f"pr_count_day#{day}") >= MAX_PRS_PER_DAY:
        return GateResult(False, f"daily cap reached ({MAX_PRS_PER_DAY}/day)")
    if state.counter_get(f"pr_count_week#{week}") >= MAX_PRS_PER_WEEK:
        return GateResult(False, f"weekly cap reached ({MAX_PRS_PER_WEEK}/week)")

    if state.counter_get(f"pr_count_day#{day}#{repo}") >= MAX_PRS_PER_REPO_PER_DAY:
        return GateResult(False, f"per-repo daily cap reached for {repo}")
    if state.counter_get(f"pr_count_week#{week}#{repo}") >= MAX_PRS_PER_REPO_PER_WEEK:
        return GateResult(False, f"per-repo weekly cap reached for {repo}")

    return GateResult(True)


def record_submission(state, repo: str, today: date | None = None) -> None:
    today = today or date.today()
    day = today.isoformat()
    week = _iso_week(today)
    state.counter_inc(f"pr_count_day#{day}")
    state.counter_inc(f"pr_count_week#{week}")
    state.counter_inc(f"pr_count_day#{day}#{repo}")
    state.counter_inc(f"pr_count_week#{week}#{repo}")
    state.counter_inc(f"open_pr#{repo}")
    state.counter_inc(f"attempt#{repo}")


def followup_budget_gate(state, today: date | None = None) -> GateResult:
    """Daily/weekly cap on follow-up Fargate launches.

    Tracked separately from `daily_budget_gate` so human-driven review or CI
    follow-up work is not throttled by speculative new-PR submissions (and
    vice versa).
    """
    today = today or date.today()
    day = today.isoformat()
    week = _iso_week(today)
    if state.counter_get(f"followup_count_day#{day}") >= MAX_FOLLOWUPS_PER_DAY:
        return GateResult(False, f"daily followup cap reached ({MAX_FOLLOWUPS_PER_DAY}/day)")
    if state.counter_get(f"followup_count_week#{week}") >= MAX_FOLLOWUPS_PER_WEEK:
        return GateResult(False, f"weekly followup cap reached ({MAX_FOLLOWUPS_PER_WEEK}/week)")
    return GateResult(True)


def record_followup(state, repo: str, today: date | None = None) -> None:
    today = today or date.today()
    day = today.isoformat()
    week = _iso_week(today)
    state.counter_inc(f"followup_count_day#{day}")
    state.counter_inc(f"followup_count_week#{week}")
    state.counter_inc(f"followup_count_day#{day}#{repo}")
    state.counter_inc(f"followup_count_week#{week}#{repo}")


def issue_attempt_gate(state, repo: str, issue_number: str | int) -> GateResult:
    failures = state.counter_get(f"agent_failure#{repo}#{issue_number}")
    if failures >= MAX_ISSUE_FAILURES:
        return GateResult(False, f"{repo}#{issue_number} has {failures} agent failures (max {MAX_ISSUE_FAILURES})")
    return GateResult(True)


def record_agent_failure(state, repo: str, issue_number: str | int) -> None:
    state.counter_inc(f"agent_failure#{repo}#{issue_number}")


def submit_delay_seconds(rng=None) -> int:
    import random
    r = rng or random
    return r.randint(SUBMIT_DELAY_MIN_SECONDS, SUBMIT_DELAY_MAX_SECONDS)


# --- Gate 2: classifier confidence ----------------------------------------

def classifier_gate(c: Candidate) -> GateResult:
    if c.confidence < MIN_CLASSIFIER_CONFIDENCE:
        return GateResult(False, f"confidence {c.confidence:.2f} < {MIN_CLASSIFIER_CONFIDENCE}")
    return GateResult(True)


# --- Gate 3: issue freshness ----------------------------------------------

def issue_freshness_gate(c: Candidate) -> GateResult:
    if c.kind != CandidateKind.ISSUE:
        return GateResult(True)
    updated = c.metadata.get("updated_at", "")
    if updated:
        from datetime import datetime, timezone
        try:
            ts = datetime.fromisoformat(updated.replace("Z", "+00:00"))
            age_days = (datetime.now(timezone.utc) - ts).days
            if age_days > 60:
                return GateResult(False, f"issue last updated {age_days}d ago (max 60)")
        except (ValueError, TypeError):
            pass
    return GateResult(True)


# --- Gate 4: competition (existing PRs for same issue) --------------------

def competition_gate(c: Candidate, token: str | None = None) -> GateResult:
    if c.kind != CandidateKind.ISSUE:
        return GateResult(True)
    issue_num = c.metadata.get("issue_number")
    if not issue_num:
        return GateResult(True)
    token = token or os.environ.get("GITHUB_TOKEN", "")
    if not token:
        return GateResult(True)
    try:
        resp = httpx.get(
            f"https://api.github.com/search/issues",
            params={
                "q": f"repo:{c.repo} is:pr is:open {issue_num} in:body",
                "per_page": 1,
            },
            headers={"Authorization": f"token {token}"},
            timeout=15,
        )
        if resp.status_code == 200:
            count = resp.json().get("total_count", 0)
            if count > 0:
                return GateResult(False, f"issue #{issue_num} already has {count} open PR(s)")
    except Exception:
        pass
    return GateResult(True)


# --- Gate 5: triage scope hint --------------------------------------------

def scope_gate(c: Candidate) -> GateResult:
    scope = (c.metadata.get("scope") or "").lower()
    if any(t in scope for t in ("across the", "throughout")):
        return GateResult(False, f"triage scope looks too broad: {scope!r}")
    return GateResult(True)


# --- Gate 5: diff size (post-fix-gen) -------------------------------------

_FILE_HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.MULTILINE)


def diff_size_gate(patch: str) -> GateResult:
    files = set(_FILE_HEADER.findall(patch))
    if len(files) > MAX_FIX_FILES:
        return GateResult(False, f"patch touches {len(files)} files > {MAX_FIX_FILES}")
    added = sum(1 for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in patch.splitlines() if ln.startswith("-") and not ln.startswith("---"))
    if added + removed > MAX_FIX_LINES:
        return GateResult(False, f"patch has {added+removed} changed lines > {MAX_FIX_LINES}")
    return GateResult(True)


# --- Composite gates ------------------------------------------------------

def gate_pre_triage(state, c: Candidate, token: str = "", *, bypass_rate_limits: bool = False) -> GateResult:
    """Pre-triage gates.

    bypass_rate_limits=True skips cooldown + daily_budget (target-URL mode) but
    still enforces classifier/freshness/competition - those are quality filters.
    """
    gates = []
    if not bypass_rate_limits:
        gates.extend([
            lambda: repo_cooldown_gate(state, c.repo),
            lambda: daily_budget_gate(state, c.repo),
        ])
    gates.extend([
        lambda: classifier_gate(c),
        lambda: issue_freshness_gate(c),
        lambda: competition_gate(c, token),
    ])
    for g in gates:
        r = g()
        if not r.passed:
            return r
    return GateResult(True)


def gate_pre_fix(state, c: Candidate, *, bypass_rate_limits: bool = False) -> GateResult:
    gates = []
    if not bypass_rate_limits:
        gates.extend([
            lambda: repo_cooldown_gate(state, c.repo),
            lambda: daily_budget_gate(state, c.repo),
        ])
    gates.append(lambda: scope_gate(c))
    for g in gates:
        r = g()
        if not r.passed:
            return r
    return GateResult(True)


def gate_pre_submit(patch: str) -> GateResult:
    return diff_size_gate(patch)
