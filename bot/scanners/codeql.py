from __future__ import annotations

from pathlib import Path

from bot.types import Candidate


def run_codeql(repo_path: Path, repo_slug: str, language: str) -> list[Candidate]:
    """CodeQL analysis. Stub - wire later, CodeQL DB build is slow so gate behind flag."""
    return []
