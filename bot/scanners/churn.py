from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path

from bot.types import Candidate, CandidateKind


def rank_churn_hotspots(
    repo_path: Path, repo_slug: str, since: str = "6.months", top_n: int = 20
) -> list[Candidate]:
    """List files with the most commits in `since` - high churn predicts defects."""
    proc = subprocess.run(
        ["git", "-C", str(repo_path), "log", f"--since={since}", "--name-only", "--pretty=format:"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        return []

    counts = Counter(
        line for line in proc.stdout.splitlines() if line and not line.startswith(" ")
    )
    return [
        Candidate(
            repo=repo_slug,
            kind=CandidateKind.CHURN,
            summary=f"Hotspot ({n} commits in {since}): {path}",
            evidence=f"{n} commits touched {path}",
            file_path=path,
            metadata={"commit_count": n},
        )
        for path, n in counts.most_common(top_n)
    ]
