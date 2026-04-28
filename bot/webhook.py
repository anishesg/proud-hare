"""GitHub webhook handler - real-time PR lifecycle events.

Receives webhook events from the GitHub App via API Gateway and
reacts immediately to review comments, PR closures/merges, and
issue state changes. Complements the polling monitor as a fast path.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from typing import Any

try:
    import boto3
except ImportError:
    boto3 = None  # type: ignore

from bot.followup import fetch_ci_logs
from bot.review import (
    classify_review,
    classify_rejection_reason,
    fetch_review_comments,
    gather_pr_feedback,
    queue_followup,
)
from bot.state import PRRecord, State

_REGION = os.environ.get("AWS_REGION", "us-east-1")
_GITHUB_SECRET_ARN = os.environ.get("GITHUB_SECRET_ARN", "")
_STATE_TABLE = os.environ.get("STATE_TABLE", "")
_ARTIFACT_BUCKET = os.environ.get("ARTIFACT_BUCKET", "")
_MAX_FOLLOWUPS_PER_PR = 2


def _load_secret() -> dict[str, str]:
    if not _GITHUB_SECRET_ARN or boto3 is None:
        return {}
    sm = boto3.client("secretsmanager", region_name=_REGION)
    val = sm.get_secret_value(SecretId=_GITHUB_SECRET_ARN)
    return json.loads(val["SecretString"])


def _verify_signature(body: bytes, signature: str, secret: str) -> bool:
    if not signature or not secret:
        return False
    expected = "sha256=" + hmac.new(
        secret.encode(), body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


def _resp(status: int, body: dict) -> dict:
    return {"statusCode": status, "body": json.dumps(body)}


def _pr_record_from_item(item: dict) -> PRRecord:
    repo = item.get("pk", "").replace("PR#", "")
    sk = item.get("sk", "")
    patch_hash_val = sk.split("#")[-1] if "#" in sk else sk
    issue_str = sk.split("#")[0] if "#" in sk else ""
    issue_number = int(issue_str) if issue_str.isdigit() else None
    return PRRecord(
        repo=repo,
        issue_number=issue_number,
        patch_hash=patch_hash_val,
        pr_number=int(item.get("pr_number", 0)),
        pr_url=item.get("pr_url", ""),
    )


# -- Event handlers --------------------------------------------------------

def _handle_pull_request_review(
    payload: dict, state: State, bedrock, token: str,
) -> dict:
    pr_data = payload.get("pull_request", {})
    repo = payload.get("repository", {}).get("full_name", "")
    pr_number = pr_data.get("number", 0)
    if not repo or not pr_number:
        return _resp(200, {"action": "ignored", "reason": "missing repo or pr_number"})

    item = state.find_pr_by_number(repo, pr_number)
    if not item:
        return _resp(200, {"action": "ignored", "reason": "not our PR"})

    review = payload.get("review", {})
    reviewer_user = review.get("user", {})
    reviewer = reviewer_user.get("login", "?")
    is_bot = reviewer_user.get("type") == "Bot"

    owner, _, name = repo.partition("/")
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    feedback = gather_pr_feedback(owner, name, pr_number, headers)
    comments_text = feedback["all_text"]

    if not comments_text:
        return _resp(200, {"action": "ignored", "reason": "no feedback content"})

    record = _pr_record_from_item(item)
    followup_count = int(item.get("followup_count", 0))
    sk = item.get("sk", "")
    patch_hash_val = sk.split("#")[-1] if "#" in sk else sk
    issue_str = sk.split("#")[0] if "#" in sk else ""
    issue_number = int(issue_str) if issue_str.isdigit() else None

    classification = classify_review(comments_text, bedrock)
    total_count = feedback["review_count"] + feedback["inline_count"] + feedback["issue_comment_count"]
    print(
        f"[webhook] {repo}#{pr_number} review from @{reviewer} "
        f"({'bot' if is_bot else 'human'}): {classification} "
        f"(inline={feedback['inline_count']} comments={feedback['issue_comment_count']})"
    )

    if classification == "rejection" and feedback["has_human_feedback"]:
        if followup_count >= _MAX_FOLLOWUPS_PER_PR:
            state.mark_abandoned(record, reason="rejected after followup")
            return _resp(200, {"action": "abandoned"})
        state.mark_closed(record, reason="rejected")
        return _resp(200, {"action": "closed"})

    if classification in ("nit", "concern", "needs_tests"):
        if followup_count < _MAX_FOLLOWUPS_PER_PR:
            queue_followup(state, repo, pr_number, comments_text, _ARTIFACT_BUCKET)
            state.update_pr_state(
                repo, issue_number, patch_hash_val, "reviewed",
                review_comments=total_count,
                followup_count=followup_count + 1,
            )
            return _resp(200, {"action": "followup_queued"})

    return _resp(200, {"action": "noted", "classification": classification})


def _handle_pull_request(
    payload: dict, state: State, bedrock, token: str,
) -> dict:
    action = payload.get("action", "")
    if action != "closed":
        return _resp(200, {"action": "ignored", "reason": f"action={action}"})

    pr_data = payload.get("pull_request", {})
    repo = payload.get("repository", {}).get("full_name", "")
    pr_number = pr_data.get("number", 0)
    if not repo or not pr_number:
        return _resp(200, {"action": "ignored"})

    item = state.find_pr_by_number(repo, pr_number)
    if not item:
        return _resp(200, {"action": "ignored", "reason": "not our PR"})

    record = _pr_record_from_item(item)

    if pr_data.get("merged"):
        state.mark_merged(record)
        print(f"[webhook] {repo}#{pr_number} merged!")
        return _resp(200, {"action": "merged"})

    owner, _, name = repo.partition("/")
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    comments_text = fetch_review_comments(owner, name, pr_number, headers)
    reason = classify_rejection_reason(comments_text, bedrock) if comments_text else "unknown"
    state.mark_closed(record, reason=reason)
    print(f"[webhook] {repo}#{pr_number} closed: {reason}")
    return _resp(200, {"action": "closed", "reason": reason})


def _handle_issue_comment(
    payload: dict, state: State, bedrock, token: str,
) -> dict:
    issue = payload.get("issue", {})
    if "pull_request" not in issue:
        return _resp(200, {"action": "ignored", "reason": "not a PR comment"})

    repo = payload.get("repository", {}).get("full_name", "")
    pr_number = issue.get("number", 0)
    if not repo or not pr_number:
        return _resp(200, {"action": "ignored"})

    item = state.find_pr_by_number(repo, pr_number)
    if not item:
        return _resp(200, {"action": "ignored", "reason": "not our PR"})

    comment = payload.get("comment", {})
    body = comment.get("body", "")
    if not body:
        return _resp(200, {"action": "ignored", "reason": "empty comment"})

    commenter_user = comment.get("user", {})
    commenter = commenter_user.get("login", "?")
    is_bot = commenter_user.get("type") == "Bot"

    owner, _, name = repo.partition("/")
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    feedback = gather_pr_feedback(owner, name, pr_number, headers)
    comments_text = feedback["all_text"]

    if not comments_text:
        return _resp(200, {"action": "ignored", "reason": "no feedback content"})

    classification = classify_review(comments_text, bedrock)
    total_count = feedback["review_count"] + feedback["inline_count"] + feedback["issue_comment_count"]
    print(
        f"[webhook] {repo}#{pr_number} comment from @{commenter} "
        f"({'bot' if is_bot else 'human'}): {classification}"
    )

    record = _pr_record_from_item(item)
    followup_count = int(item.get("followup_count", 0))
    sk = item.get("sk", "")
    patch_hash_val = sk.split("#")[-1] if "#" in sk else sk
    issue_str = sk.split("#")[0] if "#" in sk else ""
    issue_number = int(issue_str) if issue_str.isdigit() else None

    if classification == "rejection" and feedback["has_human_feedback"]:
        if followup_count >= _MAX_FOLLOWUPS_PER_PR:
            state.mark_abandoned(record, reason="rejected via comment")
            return _resp(200, {"action": "abandoned"})
        state.mark_closed(record, reason="rejected")
        return _resp(200, {"action": "closed"})

    if classification in ("nit", "concern", "needs_tests"):
        if followup_count < _MAX_FOLLOWUPS_PER_PR:
            queue_followup(state, repo, pr_number, comments_text, _ARTIFACT_BUCKET)
            state.update_pr_state(
                repo, issue_number, patch_hash_val, "reviewed",
                review_comments=total_count,
                followup_count=followup_count + 1,
            )
            return _resp(200, {"action": "followup_queued"})

    return _resp(200, {"action": "noted"})


def _handle_review_comment(
    payload: dict, state: State, bedrock, token: str,
) -> dict:
    """Handle individual inline review comments (pull_request_review_comment event)."""
    action = payload.get("action", "")
    if action != "created":
        return _resp(200, {"action": "ignored", "reason": f"action={action}"})

    pr_data = payload.get("pull_request", {})
    repo = payload.get("repository", {}).get("full_name", "")
    pr_number = pr_data.get("number", 0)
    if not repo or not pr_number:
        return _resp(200, {"action": "ignored"})

    item = state.find_pr_by_number(repo, pr_number)
    if not item:
        return _resp(200, {"action": "ignored", "reason": "not our PR"})

    comment = payload.get("comment", {})
    commenter = comment.get("user", {}).get("login", "?")
    is_bot = comment.get("user", {}).get("type") == "Bot"
    path = comment.get("path", "")
    line = comment.get("line") or comment.get("original_line", "")

    owner, _, name = repo.partition("/")
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    feedback = gather_pr_feedback(owner, name, pr_number, headers)
    comments_text = feedback["all_text"]

    if not comments_text:
        return _resp(200, {"action": "ignored", "reason": "no feedback content"})

    classification = classify_review(comments_text, bedrock)
    total_count = feedback["review_count"] + feedback["inline_count"] + feedback["issue_comment_count"]
    print(
        f"[webhook] {repo}#{pr_number} inline from @{commenter} "
        f"({'bot' if is_bot else 'human'}) on {path}:{line}: {classification}"
    )

    followup_count = int(item.get("followup_count", 0))
    sk = item.get("sk", "")
    patch_hash_val = sk.split("#")[-1] if "#" in sk else sk
    issue_str = sk.split("#")[0] if "#" in sk else ""
    issue_number = int(issue_str) if issue_str.isdigit() else None

    if classification in ("nit", "concern", "needs_tests"):
        if followup_count < _MAX_FOLLOWUPS_PER_PR:
            queue_followup(state, repo, pr_number, comments_text, _ARTIFACT_BUCKET)
            state.update_pr_state(
                repo, issue_number, patch_hash_val, "reviewed",
                review_comments=total_count,
                followup_count=followup_count + 1,
            )
            return _resp(200, {"action": "followup_queued"})

    return _resp(200, {"action": "noted", "classification": classification})


def _handle_workflow_job(
    payload: dict, state: State, bedrock, token: str,
) -> dict:
    """React to workflow job completions - queue followup if a job fails on our PR."""
    action = payload.get("action", "")
    if action != "completed":
        return _resp(200, {"action": "ignored", "reason": f"workflow_job action={action}"})

    job = payload.get("workflow_job", {})
    conclusion = job.get("conclusion", "")
    if conclusion in ("success", "skipped", "neutral", "cancelled"):
        return _resp(200, {"action": "ignored", "reason": f"job passed: {conclusion}"})

    repo = payload.get("repository", {}).get("full_name", "")
    if not repo:
        return _resp(200, {"action": "ignored"})

    head_sha = job.get("head_sha", "")
    if not head_sha:
        return _resp(200, {"action": "ignored", "reason": "no head_sha"})

    pr_number = _find_pr_for_sha(repo, head_sha, token)
    if not pr_number:
        return _resp(200, {"action": "ignored", "reason": "no PR for this SHA"})

    item = state.find_pr_by_number(repo, pr_number)
    if not item:
        return _resp(200, {"action": "ignored", "reason": "not our PR"})

    followup_count = int(item.get("followup_count", 0))
    if followup_count >= _MAX_FOLLOWUPS_PER_PR:
        return _resp(200, {"action": "ignored", "reason": "max followups reached"})

    job_name = job.get("name", "unknown")
    steps = job.get("steps", [])
    failed_steps = [
        f"  step '{s.get('name', '?')}': {s.get('conclusion', '?')}"
        for s in steps if s.get("conclusion") == "failure"
    ]
    ci_context = (
        f"CI job '{job_name}' failed with conclusion: {conclusion}\n"
        + ("\n".join(failed_steps) if failed_steps else "")
    )

    queue_followup(state, repo, pr_number, ci_context, _ARTIFACT_BUCKET)

    sk = item.get("sk", "")
    patch_hash_val = sk.split("#")[-1] if "#" in sk else sk
    issue_str = sk.split("#")[0] if "#" in sk else ""
    issue_number = int(issue_str) if issue_str.isdigit() else None
    state.update_pr_state(
        repo, issue_number, patch_hash_val, "reviewed",
        followup_count=followup_count + 1,
    )
    print(f"[webhook] {repo}#{pr_number} job '{job_name}' failed, queued followup")
    return _resp(200, {"action": "ci_followup_queued", "job": job_name})


def _find_pr_for_sha(repo: str, sha: str, token: str) -> int | None:
    """Find the PR number for a given head SHA."""
    try:
        import httpx as _httpx
        resp = _httpx.get(
            f"https://api.github.com/repos/{repo}/commits/{sha}/pulls",
            headers={"Authorization": f"token {token}", "Accept": "application/vnd.github+json"},
            timeout=15,
        )
        if resp.status_code < 300:
            prs = resp.json()
            if prs:
                return prs[0].get("number")
    except Exception:
        pass
    return None


def _handle_issues(payload: dict, state: State) -> dict:
    action = payload.get("action", "")
    if action not in ("closed", "assigned"):
        return _resp(200, {"action": "ignored", "reason": f"action={action}"})

    issue = payload.get("issue", {})
    repo = payload.get("repository", {}).get("full_name", "")
    issue_number = issue.get("number", 0)
    if not repo or not issue_number:
        return _resp(200, {"action": "ignored"})

    reason = "issue_closed" if action == "closed" else "issue_assigned"
    state.mark_issue_skip(repo, issue_number, reason)
    print(f"[webhook] {repo}#{issue_number} skipped: {reason}")
    return _resp(200, {"action": "skipped", "reason": reason})


# -- Main handler ----------------------------------------------------------

_EVENT_HANDLERS = {
    "pull_request_review": _handle_pull_request_review,
    "pull_request_review_comment": _handle_review_comment,
    "pull_request": _handle_pull_request,
    "issue_comment": _handle_issue_comment,
    "workflow_job": _handle_workflow_job,
}


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    if boto3 is None:
        return _resp(500, {"error": "boto3 not available"})

    raw_headers = event.get("headers", {})
    headers = {k.lower(): v for k, v in raw_headers.items()}
    raw_body = event.get("body", "")
    if event.get("isBase64Encoded"):
        body_bytes = base64.b64decode(raw_body)
    else:
        body_bytes = raw_body.encode() if isinstance(raw_body, str) else raw_body

    secret = _load_secret()
    webhook_secret = secret.get("webhook_secret", "")

    signature = headers.get("x-hub-signature-256", "")
    if not _verify_signature(body_bytes, signature, webhook_secret):
        print("[webhook] signature verification failed")
        return _resp(401, {"error": "invalid signature"})

    event_type = headers.get("x-github-event", "")
    delivery_id = headers.get("x-github-delivery", "")

    state = State(table_name=_STATE_TABLE or None)

    if delivery_id and not state.record_webhook_delivery(delivery_id):
        return _resp(200, {"action": "duplicate"})

    if not state.bot_enabled():
        return _resp(200, {"action": "disabled"})

    try:
        payload = json.loads(body_bytes)
    except (json.JSONDecodeError, ValueError):
        return _resp(400, {"error": "invalid JSON"})

    if event_type == "issues":
        return _handle_issues(payload, state)

    if event_type not in _EVENT_HANDLERS:
        return _resp(200, {"action": "ignored", "event": event_type})

    bedrock = boto3.client("bedrock-runtime", region_name=_REGION)
    token = secret.get("github_token", "")

    return _EVENT_HANDLERS[event_type](payload, state, bedrock, token)
