"""Pre-fix research phase - cheap Haiku calls to build a rich briefing.

Runs between triage and the Fargate agent session. Gathers context that
the agent would otherwise burn expensive Sonnet turns discovering:

  1. Issue comment analysis - what's the community consensus?
  2. Active contributor detection - is someone already fixing this?
  3. Competing PR scan - any open PRs for this issue?
  4. Related closed issues - has this been tried before?

Output: a structured research briefing injected into the agent's user prompt,
replacing the bare root_cause hypothesis from triage.

Cost: ~$0.02-0.05 per issue (Haiku input is $0.80/1M tokens).
"""
from __future__ import annotations

import json
import os
from typing import Any

import httpx

try:
    import boto3
except ImportError:
    boto3 = None  # type: ignore

from bot.types import Candidate

_REGION = os.environ.get("AWS_REGION", "us-east-1")
_HAIKU_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
_GH_API = "https://api.github.com"


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
    }


# ---------------------------------------------------------------------------
# Step 1: Fetch and summarize issue comments
# ---------------------------------------------------------------------------

def _fetch_issue_comments(
    repo_slug: str, issue_number: int, token: str, max_comments: int = 30,
) -> list[dict[str, str]]:
    owner, _, name = repo_slug.partition("/")
    resp = httpx.get(
        f"{_GH_API}/repos/{owner}/{name}/issues/{issue_number}/comments",
        headers=_gh_headers(token),
        params={"per_page": max_comments, "sort": "created", "direction": "asc"},
        timeout=20,
    )
    if resp.status_code >= 300:
        return []
    return [
        {
            "author": c.get("user", {}).get("login", "unknown"),
            "association": c.get("author_association", "NONE"),
            "body": (c.get("body") or "")[:1500],
            "created_at": c.get("created_at", ""),
        }
        for c in resp.json()
    ]


# ---------------------------------------------------------------------------
# Step 2: Check for competing open PRs
# ---------------------------------------------------------------------------

def _fetch_competing_prs(
    repo_slug: str, issue_number: int, token: str,
) -> list[dict[str, Any]]:
    resp = httpx.get(
        f"{_GH_API}/search/issues",
        headers=_gh_headers(token),
        params={
            "q": f"repo:{repo_slug} is:pr is:open {issue_number} in:body",
            "per_page": 5,
        },
        timeout=15,
    )
    if resp.status_code >= 300:
        return []
    items = resp.json().get("items", [])
    return [
        {
            "number": pr["number"],
            "title": pr["title"],
            "author": pr.get("user", {}).get("login", "unknown"),
            "association": pr.get("author_association", "NONE"),
        }
        for pr in items
    ]


# ---------------------------------------------------------------------------
# Step 3: Check for related recently-closed issues/PRs
# ---------------------------------------------------------------------------

def _fetch_related_closed(
    repo_slug: str, keywords: str, token: str,
) -> list[dict[str, str]]:
    resp = httpx.get(
        f"{_GH_API}/search/issues",
        headers=_gh_headers(token),
        params={
            "q": f"repo:{repo_slug} is:closed {keywords}",
            "per_page": 5,
            "sort": "updated",
        },
        timeout=15,
    )
    if resp.status_code >= 300:
        return []
    return [
        {
            "number": i["number"],
            "title": i["title"],
            "type": "PR" if i.get("pull_request") else "issue",
            "state_reason": i.get("state_reason", ""),
        }
        for i in resp.json().get("items", [])
    ]


# ---------------------------------------------------------------------------
# Haiku synthesis: compress all gathered context into a briefing
# ---------------------------------------------------------------------------

def _synthesize_briefing(
    candidate: Candidate,
    comments: list[dict[str, str]],
    competing_prs: list[dict[str, Any]],
    related_closed: list[dict[str, str]],
    bedrock_client: Any,
) -> dict[str, Any]:
    comment_block = ""
    if comments:
        formatted = []
        for c in comments:
            role_tag = ""
            if c["association"] in ("MEMBER", "OWNER", "COLLABORATOR"):
                role_tag = " [MAINTAINER]"
            elif c["association"] == "CONTRIBUTOR":
                role_tag = " [CONTRIBUTOR]"
            formatted.append(
                f"@{c['author']}{role_tag} ({c['created_at'][:10]}):\n{c['body']}"
            )
        comment_block = "\n---\n".join(formatted)

    competing_block = ""
    if competing_prs:
        competing_block = "\n".join(
            f"- PR #{p['number']} by @{p['author']} ({p['association']}): {p['title']}"
            for p in competing_prs
        )

    related_block = ""
    if related_closed:
        related_block = "\n".join(
            f"- {r['type']} #{r['number']}: {r['title']} ({r['state_reason']})"
            for r in related_closed
        )

    prompt = f"""You are analyzing a GitHub issue to prepare a research briefing for a developer who will write a bug fix.

## Issue
Repo: {candidate.repo}
Title: {candidate.summary}
Body (truncated):
{(candidate.evidence or '')[:3000]}

## Issue comments ({len(comments)} total)
{comment_block or '(no comments)'}

## Open PRs referencing this issue
{competing_block or '(none found)'}

## Related recently-closed issues/PRs
{related_block or '(none found)'}

## Initial triage hypothesis
{candidate.root_cause or '(none)'}

Produce a JSON research briefing. Be RUTHLESS about kill signals. Set kill=true if ANY of the following hold:
  1. A [MAINTAINER] comment calls the behavior "expected", "by design", "intentional", or "wontfix".
  2. A [MAINTAINER] suggests a config/env-var/workflow workaround rather than a code change (e.g. "use env var X", "run from the same directory", "set option Y"). This means they do NOT want a patch.
  3. The fix is already merged or in an open PR by another contributor.
  4. The maintainers have asked for design discussion / RFC before any code change.
  5. The issue is a feature request, not a bug, and no maintainer has greenlit the feature.
Opening a PR against any of these guarantees rejection, so kill early.

Return ONLY this JSON:
{{
  "kill": <bool - true if we should NOT attempt this issue>,
  "kill_reason": "<if kill=true: one sentence why>",
  "root_cause_consensus": "<what the comments/discussion say the root cause is, or null if no consensus>",
  "active_fixers": ["<github usernames actively working on a fix>"],
  "competing_pr_numbers": [<PR numbers that address this issue>],
  "maintainer_hints": "<any guidance from maintainers about desired approach, or null>",
  "corrected_root_cause": "<your best root cause assessment incorporating ALL evidence, not just the issue body>",
  "risk_assessment": "<low/medium/high - factoring in discussion complexity>",
  "approach_suggestion": "<1-2 sentence suggestion for the fix approach, informed by the discussion>",
  "key_files_mentioned": ["<files/functions mentioned in comments as relevant>"],
  "context_for_agent": "<2-4 sentence briefing the developer should read before starting. Include any non-obvious constraints, competing approaches discussed, or traps to avoid.>"
}}"""

    try:
        resp = bedrock_client.converse(
            modelId=_HAIKU_MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 1000},
        )
        text = resp["output"]["message"]["content"][0]["text"]
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start : end + 1])
    except Exception as exc:
        print(f"[research] synthesis failed: {exc}")

    return {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def research_issue(
    candidate: Candidate,
    token: str,
    bedrock_client: Any | None = None,
) -> dict[str, Any]:
    """Run pre-fix research on an issue candidate.

    Returns a briefing dict. If briefing["kill"] is True, the candidate should
    be dropped before spending money on Sonnet.
    """
    issue_number = candidate.metadata.get("issue_number")
    if not issue_number:
        return {}

    if bedrock_client is None and boto3 is not None:
        bedrock_client = boto3.client("bedrock-runtime", region_name=_REGION)
    if bedrock_client is None:
        return {}

    comments = _fetch_issue_comments(
        candidate.repo, issue_number, token,
    )
    competing_prs = _fetch_competing_prs(
        candidate.repo, issue_number, token,
    )

    title_keywords = " ".join(candidate.summary.split()[:6])
    related_closed = _fetch_related_closed(
        candidate.repo, title_keywords, token,
    )

    briefing = _synthesize_briefing(
        candidate, comments, competing_prs, related_closed, bedrock_client,
    )

    # Attach raw data for downstream use
    briefing["_comment_count"] = len(comments)
    briefing["_competing_pr_count"] = len(competing_prs)
    briefing["_has_maintainer_comment"] = any(
        c["association"] in ("MEMBER", "OWNER", "COLLABORATOR") for c in comments
    )

    return briefing
