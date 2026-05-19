"""Dynamic budget for agent sessions.

Budget is now dollar-based via --max-budget-usd. The CLI handles token
management, compaction, and caching internally.
"""
from __future__ import annotations

from dataclasses import dataclass

_REPO_SIZE_HEURISTIC: dict[str, str] = {
    "apache/airflow": "monorepo",
    "ray-project/ray": "large",
}


@dataclass
class TurnBudget:
    max_turns: int
    max_input_tokens: int
    max_output_tokens: int
    max_wall_seconds: int
    max_budget_usd: float = 1.00


def compute_turn_budget(
    repo_slug: str,
    language: str = "unknown",
    risk_level: str = "medium",
) -> TurnBudget:
    size = _REPO_SIZE_HEURISTIC.get(repo_slug, "medium")

    # Diagnosis-driven caps: prior runs burned 60-107 turns exploring. Hard-cap
    # at 35 (small/medium) / 45 (large) - the model is forced to produce
    # artifacts within the budget. Budget-check hook escalates pressure at
    # 40% / 65% / 85% and at the final turn.
    turns = {"small": 30, "medium": 35, "large": 45, "monorepo": 50}[size]
    if risk_level == "low":
        turns = max(20, turns - 10)

    wall = {
        "small": 15 * 60,
        "medium": 20 * 60,
        "large": 30 * 60,
        "monorepo": 40 * 60,
    }[size]

    if risk_level == "low":
        wall = int(wall * 0.7)

    # All runs use Sonnet 4.5 which is 5x cheaper than Opus.
    budget_usd = {
        "low": 0.60,
        "medium": 1.00,
        "high": 1.25,
    }.get(risk_level, 1.00)

    return TurnBudget(
        max_turns=turns,
        max_input_tokens=1_500_000,
        max_output_tokens=150_000,
        max_wall_seconds=wall,
        max_budget_usd=budget_usd,
    )
