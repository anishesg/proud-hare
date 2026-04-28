"""Shared review classification and follow-up logic.

Used by both the polling monitor and the real-time webhook handler.
"""
from __future__ import annotations

import json
import os
import time as _time
from typing import Any

try:
    import boto3
    import httpx
except ImportError:
    boto3 = None  # type: ignore
    httpx = None  # type: ignore

from bot.state import State

_REGION = os.environ.get("AWS_REGION", "us-east-1")
_GH_API = "https://api.github.com"


def classify_review(comments_text: str, bedrock_client) -> str:
    prompt = (
        "Classify this PR feedback to decide what action the contributor needs.\n\n"
        "RULES:\n"
        "- If ANY specific code changes are suggested (even if overall tone is "
        "positive, e.g. 'LGTM but consider...', 'safe to merge, a few things...'), "
        "that is NOT approval.\n"
        "- 'approval' means ONLY pure approval with zero actionable code suggestions.\n"
        "- Bot reviews (Greptile, Codex, etc.) that suggest code changes ARE actionable.\n"
        "- If both approval AND suggestions exist, classify by the suggestions.\n"
        "- Inline code comments requesting changes always count as actionable.\n\n"
        "Categories:\n"
        "- nit: minor suggestions (style, naming, small improvements, hoisting constants)\n"
        "- concern: substantive changes needed (logic fixes, refactoring, missing edge cases)\n"
        "- needs_tests: reviewer specifically asks for tests to be added\n"
        "- rejection: reviewer wants the PR closed or fundamentally reworked\n"
        "- approval: pure approval, no actionable suggestions whatsoever\n\n"
        f"Feedback:\n{comments_text[:4000]}\n\n"
        "Return ONLY the classification word, nothing else."
    )
    try:
        resp = bedrock_client.converse(
            modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 20},
        )
        text = resp["output"]["message"]["content"][0]["text"].strip().lower()
        for cat in ("nit", "concern", "needs_tests", "rejection", "approval"):
            if cat in text:
                return cat
        return "concern"
    except Exception:
        return "concern"


# ---------------------------------------------------------------------------
# Comprehensive feedback gathering
# ---------------------------------------------------------------------------

def gather_pr_feedback(
    owner: str, name: str, pr_number: int, headers: dict,
) -> dict[str, Any]:
    """Fetch ALL feedback on a PR: reviews, inline comments, issue comments.

    Tags each item with [BOT] or [HUMAN] and author_association so the
    classifier can weigh them appropriately.  Bot feedback is included as
    actionable input but does not drive lifecycle decisions (rejection/abandon).
    """
    reviews: list[dict] = []
    inline_comments: list[dict] = []
    issue_comments: list[dict] = []
    parts: list[str] = []

    try:
        resp = httpx.get(
            f"{_GH_API}/repos/{owner}/{name}/pulls/{pr_number}/reviews",
            headers=headers, timeout=15,
        )
        if resp.status_code < 300:
            reviews = resp.json()
    except Exception:
        pass

    try:
        resp = httpx.get(
            f"{_GH_API}/repos/{owner}/{name}/pulls/{pr_number}/comments",
            headers=headers, params={"per_page": 100}, timeout=15,
        )
        if resp.status_code < 300:
            inline_comments = resp.json()
    except Exception:
        pass

    try:
        resp = httpx.get(
            f"{_GH_API}/repos/{owner}/{name}/issues/{pr_number}/comments",
            headers=headers, params={"per_page": 100}, timeout=15,
        )
        if resp.status_code < 300:
            issue_comments = resp.json()
    except Exception:
        pass

    has_human_feedback = False

    for r in reviews:
        if not r.get("body"):
            continue
        user = r.get("user", {})
        login = user.get("login", "?")
        is_bot = user.get("type") == "Bot"
        if not is_bot:
            has_human_feedback = True
        tag = "[BOT]" if is_bot else "[HUMAN]"
        assoc = r.get("author_association", "NONE")
        state = r.get("state", "?")
        parts.append(
            f"{tag} [Review by @{login}, {assoc}, state={state}]:\n"
            f"{r['body'][:3000]}"
        )

    for c in inline_comments:
        if not c.get("body"):
            continue
        user = c.get("user", {})
        login = user.get("login", "?")
        is_bot = user.get("type") == "Bot"
        if not is_bot:
            has_human_feedback = True
        tag = "[BOT]" if is_bot else "[HUMAN]"
        assoc = c.get("author_association", "NONE")
        path = c.get("path", "")
        line = c.get("line") or c.get("original_line", "")
        loc = f" on {path}:{line}" if path else ""
        parts.append(
            f"{tag} [Inline by @{login}{loc}, {assoc}]:\n"
            f"{c['body'][:2000]}"
        )

    for c in issue_comments:
        if not c.get("body"):
            continue
        user = c.get("user", {})
        login = user.get("login", "?")
        is_bot = user.get("type") == "Bot"
        if not is_bot:
            has_human_feedback = True
        tag = "[BOT]" if is_bot else "[HUMAN]"
        assoc = c.get("author_association", "NONE")
        parts.append(
            f"{tag} [Comment by @{login}, {assoc}]:\n"
            f"{c['body'][:3000]}"
        )

    return {
        "all_text": "\n\n---\n\n".join(parts),
        "has_human_feedback": has_human_feedback,
        "review_count": len(reviews),
        "inline_count": len(inline_comments),
        "issue_comment_count": len(issue_comments),
    }


def classify_rejection_reason(comments_text: str, bedrock_client) -> str:
    prompt = (
        "A PR was closed without merge. Based on the review comments below, "
        "classify why: duplicate, wrong_approach, test_insufficient, "
        "out_of_scope, style_mismatch, stale, other.\n\n"
        f"Comments:\n{comments_text[:3000]}\n\n"
        "Return ONLY the classification word."
    )
    try:
        resp = bedrock_client.converse(
            modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 20},
        )
        return resp["output"]["message"]["content"][0]["text"].strip().lower()
    except Exception:
        return "other"


def fetch_review_comments(owner: str, name: str, pr_number: int, headers: dict) -> str:
    """Legacy: fetches inline comments only. Use gather_pr_feedback() for full context."""
    try:
        resp = httpx.get(
            f"{_GH_API}/repos/{owner}/{name}/pulls/{pr_number}/comments",
            headers=headers, timeout=15,
        )
        if resp.status_code >= 300:
            return ""
        comments = resp.json()
        return "\n\n".join(
            f"[{c.get('user', {}).get('login', '?')}]: {c.get('body', '')}"
            for c in comments if c.get("body")
        )
    except Exception:
        return ""


def queue_followup(
    state: State,
    repo: str,
    pr_number: int,
    comments_text: str,
    artifact_bucket: str,
    *,
    verbose: bool = True,
) -> None:
    """Stash context in S3 + enqueue a debounced SQS event.

    The SQS FIFO queue has a 5-min delivery delay and content-based
    deduplication, so bursts of reviewer activity (e.g. 5 inline comments
    in 30 seconds) collapse into a single followup invocation. The
    MessageGroupId pins each PR to a single in-flight message, so
    concurrent webhooks on the same PR queue serially instead of racing.
    """
    if boto3 is None or not artifact_bucket:
        return
    s3 = boto3.client("s3", region_name=_REGION)
    key = f"followups/{repo.replace('/', '__')}/{pr_number}/review_comments.txt"
    s3.put_object(
        Bucket=artifact_bucket, Key=key,
        Body=comments_text.encode(), ContentType="text/plain",
    )
    state.queue_followup(repo, pr_number, f"s3://{artifact_bucket}/{key}")

    queue_url = os.environ.get("FOLLOWUP_QUEUE_URL", "")
    if queue_url:
        try:
            sqs = boto3.client("sqs", region_name=_REGION)
            sqs.send_message(
                QueueUrl=queue_url,
                MessageBody=json.dumps({
                    "repo": repo,
                    "pr_number": pr_number,
                    "context_s3": f"s3://{artifact_bucket}/{key}",
                    "enqueued_at": int(_time.time()),
                }),
                MessageGroupId=f"{repo}#{pr_number}",
            )
            if verbose:
                print(f"[review] queued follow-up for {repo}#{pr_number} (SQS FIFO, 5-min debounce)")
        except Exception as exc:
            print(f"[review] SQS enqueue failed for {repo}#{pr_number}: {exc}")
    else:
        if verbose:
            print(f"[review] queued follow-up for {repo}#{pr_number} (no SQS queue configured)")
