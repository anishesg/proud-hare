"""Pre-flight checks before spinning up an expensive Fargate agent session.

Avoids wasting ~$3 on an issue that was closed since the scan, or a fork
that doesn't exist.
"""
from __future__ import annotations

import httpx

from bot.selectivity import GateResult


def preflight_check(
    repo_slug: str,
    issue_number: int,
    fork_owner: str,
    token: str,
) -> GateResult:
    headers = {"Authorization": f"bearer {token}", "Accept": "application/vnd.github+json"}
    owner, _, name = repo_slug.partition("/")

    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{name}/issues/{issue_number}",
            headers=headers, timeout=15,
        )
        if resp.status_code == 404:
            return GateResult(False, f"issue #{issue_number} not found")
        if resp.status_code >= 400:
            return GateResult(False, f"issue check failed: HTTP {resp.status_code}")
        data = resp.json()
        if data.get("state") != "open":
            return GateResult(False, f"issue #{issue_number} is {data.get('state')}")
        if data.get("assignee"):
            return GateResult(False, f"issue #{issue_number} is now assigned")
    except httpx.HTTPError as exc:
        return GateResult(False, f"issue check error: {exc}")

    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{fork_owner}/{name}",
            headers=headers, timeout=15,
        )
        if resp.status_code == 404:
            return GateResult(False, f"fork {fork_owner}/{name} does not exist")
    except httpx.HTTPError:
        pass

    return GateResult(True)
