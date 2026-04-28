"""PR Monitor Lambda: tracks lifecycle of all open PRs.

Runs on a 30-minute EventBridge schedule. For each open/draft PR:
  - Checks if merged → record success, decrement open_pr counter
  - Checks if closed without merge → record rejection, set cooldown
  - Checks for new review comments → classify feedback, queue follow-up or abandon
  - Auto-undrafts draft PRs once CI checks pass (marks ready for review)
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone, timedelta
from typing import Any

try:
    import boto3
    import httpx
except ImportError:
    boto3 = None  # type: ignore
    httpx = None  # type: ignore

from bot.followup import check_and_queue_ci_failures, fetch_ci_logs
from bot.pr import GitHubAppAuth
from bot.pr_lifecycle import close_own_pr, decide_close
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


def _check_pr(pr_item: dict, token: str, state: State, bedrock_client, github_token: str = "") -> str:
    repo = pr_item.get("pk", "").replace("PR#", "")
    sk = pr_item.get("sk", "")
    pr_number = int(pr_item.get("pr_number", 0))
    pr_url = pr_item.get("pr_url", "")
    followup_count = int(pr_item.get("followup_count", 0))

    if not repo or not pr_number:
        return "skip"

    owner, _, name = repo.partition("/")
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}

    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{name}/pulls/{pr_number}",
            headers=headers, timeout=15,
        )
        if resp.status_code >= 400:
            return "api_error"
        pr_data = resp.json()
    except Exception:
        return "api_error"

    patch_hash_val = sk.split("#")[-1] if "#" in sk else sk
    issue_number_str = sk.split("#")[0] if "#" in sk else ""
    issue_number = int(issue_number_str) if issue_number_str.isdigit() else None

    record = PRRecord(repo=repo, issue_number=issue_number, patch_hash=patch_hash_val,
                      pr_number=pr_number, pr_url=pr_url)

    if pr_data.get("merged"):
        state.mark_merged(record)
        print(f"[monitor] {repo}#{pr_number} merged!")
        return "merged"

    if pr_data.get("state") == "closed":
        comments_text = fetch_review_comments(owner, name, pr_number, headers)
        reason = classify_rejection_reason(comments_text, bedrock_client) if comments_text else "unknown"
        state.mark_closed(record, reason=reason)
        print(f"[monitor] {repo}#{pr_number} closed: {reason}")
        return "closed"

    feedback = gather_pr_feedback(owner, name, pr_number, headers)
    total_count = feedback["review_count"] + feedback["inline_count"] + feedback["issue_comment_count"]
    prev_count = int(pr_item.get("review_comments", 0))

    # Lifecycle check: should we auto-close this PR?
    # Runs on every monitor tick, not gated on new-feedback, so we catch
    # "linked issue was closed by another PR" even when no comments arrived.
    try:
        decision = decide_close(
            repo=repo,
            pr_number=pr_number,
            issue_number=issue_number,
            pr_data=pr_data,
            feedback=feedback,
            token=token,  # installation token is fine for read-only checks
            bedrock_client=bedrock_client,
        )
    except Exception as exc:
        print(f"[monitor] close-decision error for {repo}#{pr_number}: {exc}")
        decision = None
    if decision and decision.should_close:
        # close_own_pr PATCHes pulls/{n} - needs our PAT since the App isn't
        # installed on upstream repos.
        closed = close_own_pr(
            repo=repo, pr_number=pr_number,
            comment_body=decision.comment,
            token=github_token or token,
        )
        if closed:
            state.mark_closed(record, reason=f"auto_close:{decision.reason}")
            print(f"[monitor] {repo}#{pr_number} auto-closed ({decision.reason})")
            return "closed"

    if total_count > prev_count:
        comments_text = feedback["all_text"]
        if comments_text:
            classification = classify_review(comments_text, bedrock_client)
            print(
                f"[monitor] {repo}#{pr_number} new feedback: {classification} "
                f"(reviews={feedback['review_count']} inline={feedback['inline_count']} "
                f"comments={feedback['issue_comment_count']} human={feedback['has_human_feedback']})"
            )

            if classification == "rejection" and feedback["has_human_feedback"]:
                if followup_count >= _MAX_FOLLOWUPS_PER_PR:
                    state.mark_abandoned(record, reason="rejected after followup")
                    return "abandoned"
                state.mark_closed(record, reason="rejected")
                return "closed"

            if classification in ("nit", "concern", "needs_tests"):
                if followup_count < _MAX_FOLLOWUPS_PER_PR:
                    queue_followup(state, repo, pr_number, comments_text, _ARTIFACT_BUCKET)
                    state.update_pr_state(repo, issue_number, patch_hash_val, "reviewed",
                                         review_comments=total_count,
                                         followup_count=followup_count + 1)
                    return "followup_queued"

        state.update_pr_state(repo, issue_number, patch_hash_val, "reviewed",
                             review_comments=total_count)

    if pr_data.get("draft"):
        ci_result = fetch_ci_logs(repo, pr_number, token)
        if ci_result.get("status") == "passed":
            _undraft_pr(owner, name, pr_number, headers)
            state.update_pr_state(repo, issue_number, patch_hash_val, "open")
            print(f"[monitor] {repo}#{pr_number} undrafted - CI green")

    return "ok"


def _undraft_pr(owner: str, name: str, pr_number: int, headers: dict) -> None:
    try:
        httpx.patch(
            f"https://api.github.com/repos/{owner}/{name}/pulls/{pr_number}",
            json={"draft": False},
            headers=headers, timeout=15,
        )
    except Exception:
        pass


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    if boto3 is None:
        return {"checked": 0}

    state = State(table_name=_STATE_TABLE or None)
    if not state.bot_enabled():
        return {"checked": 0, "reason": "kill switch on"}

    secret = _load_secret()
    app_id = secret.get("app_id", "")
    if not app_id or app_id == "FILL_ME_IN":
        return {"checked": 0, "reason": "GitHub App not configured"}

    auth = GitHubAppAuth(
        app_id=app_id,
        private_key_pem=secret["private_key"],
        installation_id=secret["installation_id"],
    )
    token = auth.installation_token()
    github_token = secret.get("github_token", token)
    bedrock = boto3.client("bedrock-runtime", region_name=_REGION)

    open_prs = state.list_open_prs()
    print(f"[monitor] checking {len(open_prs)} open PRs")

    results = {"merged": 0, "closed": 0, "followup_queued": 0, "ok": 0, "errors": 0}
    for pr_item in open_prs:
        try:
            result = _check_pr(pr_item, token, state, bedrock, github_token=github_token)
            results[result] = results.get(result, 0) + 1
        except Exception as exc:
            print(f"[monitor] error checking PR: {exc}")
            results["errors"] += 1
    ci_queued = check_and_queue_ci_failures(state, github_token)
    results["ci_followups_queued"] = ci_queued

    print(f"[monitor] results: {results}")
    return {"checked": len(open_prs), **results}
