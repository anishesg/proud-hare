from __future__ import annotations

from pathlib import Path

from bot.types import Candidate


def run_osv_scanner(repo_path: Path, repo_slug: str) -> list[Candidate]:
    """OSV-Scanner dependency CVE check. Stub - wire osv-scanner CLI later."""
    return []
