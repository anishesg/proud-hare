from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from bot.types import Candidate, CandidateKind


def run_semgrep(repo_path: Path, repo_slug: str, config: str = "auto") -> list[Candidate]:
    """Run Semgrep on a cloned repo and return Candidates.

    Requires `semgrep` on PATH. Returns [] if semgrep isn't installed so the
    pipeline can still smoke-test without it.
    """
    if shutil.which("semgrep") is None:
        return []

    proc = subprocess.run(
        ["semgrep", "--config", config, "--json", "--quiet", "--timeout", "120", str(repo_path)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode not in (0, 1):
        return []

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []

    candidates: list[Candidate] = []
    for finding in payload.get("results", []):
        rel_path = Path(finding.get("path", "")).relative_to(repo_path) \
            if Path(finding.get("path", "")).is_absolute() \
            else Path(finding.get("path", ""))
        candidates.append(
            Candidate(
                repo=repo_slug,
                kind=CandidateKind.SEMGREP,
                summary=finding.get("extra", {}).get("message", finding.get("check_id", "")),
                evidence=json.dumps(
                    {
                        "rule": finding.get("check_id"),
                        "severity": finding.get("extra", {}).get("severity"),
                        "lines": finding.get("extra", {}).get("lines"),
                    }
                ),
                file_path=str(rel_path),
                line=finding.get("start", {}).get("line"),
                metadata={"rule_id": finding.get("check_id")},
            )
        )
    return candidates
