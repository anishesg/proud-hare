"""Priority scoring for candidate selection.

Higher score = higher priority. Tier 1 repos (FAANG/AI companies)
get a significant boost since they carry the most resume value.
"""
from __future__ import annotations

from bot.types import Candidate

_ADVERTISED = {"good first issue", "help wanted", "up for grabs", "contributor-friendly"}


def priority_score(candidate: Candidate, state, tier: int = 1) -> float:
    score = max(candidate.confidence, 0.5)

    rate = state.repo_success_rate(candidate.repo)
    score *= (0.5 + rate)

    labels = {str(l).lower() for l in candidate.metadata.get("labels", [])}
    if labels & _ADVERTISED:
        score *= 1.6

    open_count = state.counter_get(f"open_pr#{candidate.repo}")
    score *= max(0.1, 1.0 - (open_count * 0.2))

    risk = (candidate.risk_level or "medium").lower()
    if risk == "low":
        score *= 1.5
    elif risk == "medium":
        score *= 0.8
    elif risk == "high":
        score *= 0.4

    if tier == 1:
        score *= 1.5
    elif tier == 2:
        score *= 1.0

    return round(score, 4)
