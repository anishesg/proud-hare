"""Tests for the deep contributor pipeline."""
from __future__ import annotations

import pytest

from bot.deep_contributor import (
    HIGH_VALUE_ORGS,
    MAX_ADOPTED_REPOS,
    MIN_MERGES_TO_ADOPT,
    AdoptedRepo,
    _compute_health,
    _is_bug_issue,
    _is_feature_issue,
    _repo_org,
    find_promotion_candidates,
    get_adopted_repos,
    run_health_checks,
)
from bot.state import State


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    State._local_counters.clear()  # type: ignore[attr-defined]


def test_repo_org_extraction() -> None:
    assert _repo_org("anthropics/claude-code-action") == "anthropics"
    assert _repo_org("google-deepmind/mujoco") == "google-deepmind"
    assert _repo_org("ollama/ollama") == "ollama"


def test_high_value_orgs_contains_expected() -> None:
    for org in ("anthropics", "openai", "google", "huggingface", "ollama", "meta"):
        assert org in HIGH_VALUE_ORGS


def test_is_feature_issue() -> None:
    assert _is_feature_issue(["enhancement"], "Add X feature")
    assert _is_feature_issue(["Feature Request"], "thing")
    assert not _is_feature_issue(["bug"], "Fix crash")
    assert not _is_feature_issue([], "something")


def test_is_bug_issue() -> None:
    assert _is_bug_issue(["bug"])
    assert _is_bug_issue(["good first issue"])
    assert _is_bug_issue(["help wanted"])
    assert not _is_bug_issue(["enhancement"])
    assert not _is_bug_issue([])


def test_find_promotion_candidates_filters_by_org_and_count() -> None:
    s = State()
    # High-value org with enough merges
    for _ in range(MIN_MERGES_TO_ADOPT):
        s.counter_inc("success#anthropics/claude-code-action")
    # High-value org but not enough merges
    s.counter_inc("success#openai/openai-node")
    # Not a high-value org
    for _ in range(5):
        s.counter_inc("success#random-person/random-repo")

    candidates = find_promotion_candidates(s)
    slugs = [c["slug"] for c in candidates]
    assert "anthropics/claude-code-action" in slugs
    assert "openai/openai-node" not in slugs
    assert "random-person/random-repo" not in slugs


def test_compute_health_full_score() -> None:
    s = State()
    repo = AdoptedRepo(
        slug="anthropics/test",
        org="anthropics",
        merged_count=5,
        adopted_at="2026-04-01T00:00:00Z",
        last_merge_at="2026-04-22T00:00:00Z",
    )
    score = _compute_health(repo, s)
    assert score >= 0.8


def test_compute_health_penalizes_failures() -> None:
    s = State()
    for _ in range(4):
        s.counter_inc("failure#anthropics/test")
    repo = AdoptedRepo(
        slug="anthropics/test",
        org="anthropics",
        merged_count=2,
        adopted_at="2026-04-01T00:00:00Z",
        last_merge_at="2026-04-22T00:00:00Z",
    )
    score = _compute_health(repo, s)
    assert score < 0.8


def test_get_adopted_repos_returns_empty_for_local_state() -> None:
    s = State()
    assert get_adopted_repos(s) == []
