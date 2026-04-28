"""Per-repo PR guidelines pre-processor.

Crawls a repo's CONTRIBUTING.md, PR templates, recent merged external PRs,
and commit messages to produce a structured "playbook" - injected into
the agent's system prompt so it formats PRs correctly from turn 1.

Results are cached in S3 with a 7-day TTL to avoid redundant API calls.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

try:
    import boto3
except ImportError:
    boto3 = None  # type: ignore

_REGION = os.environ.get("AWS_REGION", "us-east-1")
_ARTIFACT_BUCKET = os.environ.get("ARTIFACT_BUCKET", "")
_CACHE_TTL_DAYS = 7
_CACHE_PREFIX = "pr_guidelines/"

_HAIKU_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"

_GH_API = "https://api.github.com"


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
    }


def _fetch_file(owner: str, name: str, path: str, token: str) -> str | None:
    resp = httpx.get(
        f"{_GH_API}/repos/{owner}/{name}/contents/{path}",
        headers=_gh_headers(token),
        timeout=15,
    )
    if resp.status_code >= 300:
        return None
    data = resp.json()
    if data.get("encoding") == "base64":
        import base64
        return base64.b64decode(data["content"]).decode("utf-8", errors="replace")
    return data.get("content")


def _fetch_pr_templates(owner: str, name: str, token: str) -> str | None:
    candidates = [
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/pull_request_template.md",
        "PULL_REQUEST_TEMPLATE.md",
        "pull_request_template.md",
        "docs/PULL_REQUEST_TEMPLATE.md",
    ]
    for path in candidates:
        content = _fetch_file(owner, name, path, token)
        if content:
            return content
    return None


def _fetch_contributing(owner: str, name: str, token: str) -> str | None:
    candidates = [
        "CONTRIBUTING.md",
        "contributing.md",
        ".github/CONTRIBUTING.md",
        "docs/CONTRIBUTING.md",
        "docs/contributing.md",
    ]
    for path in candidates:
        content = _fetch_file(owner, name, path, token)
        if content:
            return content
    return None


def _fetch_recent_merged_prs(owner: str, name: str, token: str, count: int = 5) -> list[dict]:
    """Fetch recently merged PRs from external contributors (non-members)."""
    resp = httpx.get(
        f"{_GH_API}/repos/{owner}/{name}/pulls",
        headers=_gh_headers(token),
        params={"state": "closed", "sort": "updated", "direction": "desc", "per_page": 30},
        timeout=20,
    )
    if resp.status_code >= 300:
        return []

    prs = resp.json()
    external_merged = []
    for pr in prs:
        if not pr.get("merged_at"):
            continue
        if pr.get("author_association") in ("MEMBER", "OWNER", "COLLABORATOR"):
            continue
        external_merged.append({
            "number": pr["number"],
            "title": pr["title"],
            "body": (pr.get("body") or "")[:2000],
        })
        if len(external_merged) >= count:
            break
    return external_merged


def _fetch_recent_commit_messages(owner: str, name: str, token: str, count: int = 20) -> list[str]:
    resp = httpx.get(
        f"{_GH_API}/repos/{owner}/{name}/commits",
        headers=_gh_headers(token),
        params={"per_page": count},
        timeout=15,
    )
    if resp.status_code >= 300:
        return []
    return [c["commit"]["message"].split("\n")[0] for c in resp.json()]


def _distill_with_haiku(
    repo_slug: str,
    contributing: str | None,
    pr_template: str | None,
    merged_prs: list[dict],
    commit_messages: list[str],
    bedrock_client: Any,
) -> str:
    """Use Haiku to distill raw signals into a structured playbook."""

    context_parts = [f"Repository: {repo_slug}\n"]

    if contributing:
        context_parts.append(f"## CONTRIBUTING.md (truncated)\n{contributing[:6000]}\n")

    if pr_template:
        context_parts.append(f"## PR Template\n{pr_template[:3000]}\n")

    if merged_prs:
        pr_examples = "\n\n".join(
            f"### PR #{p['number']}: {p['title']}\n{p['body'][:800]}"
            for p in merged_prs[:3]
        )
        context_parts.append(f"## Recently merged external PRs\n{pr_examples}\n")

    if commit_messages:
        context_parts.append(
            f"## Recent commit messages\n" + "\n".join(f"- {m}" for m in commit_messages[:15]) + "\n"
        )

    context = "\n".join(context_parts)

    prompt = f"""Analyze this repository's contribution conventions and produce a structured playbook that a contributor should follow when submitting a PR.

{context}

Produce a concise playbook covering ONLY what you can determine from the evidence above. Use this exact format:

## Commit message format
[conventional commits? scope required? prefix style? examples from the repo]

## PR title format
[does it follow commit message style? prefix required? examples]

## PR body structure
[required sections from template? checklist items? what must be filled in?]

## Required checks or steps
[tests to run? linting? specific commands mentioned in CONTRIBUTING?]

## Style notes
[anything else: no emojis, sign-off required, link issue with Fixes #N, etc.]

Be specific and factual. If a section has no evidence, write "No specific convention found." Do NOT invent requirements that aren't supported by the evidence."""

    try:
        resp = bedrock_client.converse(
            modelId=_HAIKU_MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 1500, "temperature": 0.0},
        )
        return resp["output"]["message"]["content"][0]["text"]
    except Exception as exc:
        return f"Error generating playbook: {exc}"


def _cache_key(repo_slug: str) -> str:
    return f"{_CACHE_PREFIX}{repo_slug.replace('/', '__')}.json"


def _load_cached(repo_slug: str, s3_client: Any) -> dict | None:
    if not _ARTIFACT_BUCKET or s3_client is None:
        return None
    try:
        resp = s3_client.get_object(Bucket=_ARTIFACT_BUCKET, Key=_cache_key(repo_slug))
        data = json.loads(resp["Body"].read())
        if data.get("expires_at", 0) > time.time():
            return data
    except Exception:
        pass
    return None


def _save_cached(repo_slug: str, playbook: str, s3_client: Any) -> None:
    if not _ARTIFACT_BUCKET or s3_client is None:
        return
    data = {
        "repo": repo_slug,
        "playbook": playbook,
        "created_at": time.time(),
        "expires_at": time.time() + _CACHE_TTL_DAYS * 86400,
    }
    try:
        s3_client.put_object(
            Bucket=_ARTIFACT_BUCKET,
            Key=_cache_key(repo_slug),
            Body=json.dumps(data),
            ContentType="application/json",
        )
    except Exception:
        pass


def get_pr_guidelines(
    repo_slug: str,
    token: str,
    bedrock_client: Any | None = None,
    s3_client: Any | None = None,
) -> str:
    """Return the PR guidelines playbook for a repo, using cache when available."""
    if s3_client:
        cached = _load_cached(repo_slug, s3_client)
        if cached:
            return cached["playbook"]

    owner, _, name = repo_slug.partition("/")

    contributing = _fetch_contributing(owner, name, token)
    pr_template = _fetch_pr_templates(owner, name, token)
    merged_prs = _fetch_recent_merged_prs(owner, name, token)
    commit_messages = _fetch_recent_commit_messages(owner, name, token)

    if bedrock_client:
        playbook = _distill_with_haiku(
            repo_slug, contributing, pr_template, merged_prs, commit_messages, bedrock_client,
        )
    else:
        playbook = _build_fallback_playbook(
            repo_slug, contributing, pr_template, merged_prs, commit_messages,
        )

    if s3_client:
        _save_cached(repo_slug, playbook, s3_client)

    return playbook


def _build_fallback_playbook(
    repo_slug: str,
    contributing: str | None,
    pr_template: str | None,
    merged_prs: list[dict],
    commit_messages: list[str],
) -> str:
    """Build a playbook without Bedrock (used in local dev / offline mode)."""
    parts = [f"# PR Guidelines for {repo_slug}\n"]

    if contributing:
        parts.append(f"## CONTRIBUTING.md summary\n{contributing[:3000]}\n")

    if pr_template:
        parts.append(f"## PR template (fill this in)\n{pr_template}\n")

    if merged_prs:
        parts.append("## Example merged PR titles")
        for p in merged_prs[:3]:
            parts.append(f"- {p['title']}")
        parts.append("")

    if commit_messages:
        parts.append("## Recent commit message style")
        for m in commit_messages[:10]:
            parts.append(f"- {m}")
        parts.append("")

    if not any([contributing, pr_template, merged_prs, commit_messages]):
        parts.append("No specific conventions found. Use standard practices.\n")

    return "\n".join(parts)
