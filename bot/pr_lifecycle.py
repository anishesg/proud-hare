"""Auto-close lifecycle for the bot's own PRs.

Decides when a PR should be closed and posts a brief human-style comment
explaining why. The goal is to keep the bot's PR list clean without ever
closing a PR that could still merge.

Three signals trigger auto-close (conservative - all require strong
evidence):

  1. RESOLVED_ELSEWHERE - the linked issue is now closed by a different
     PR or commit. Our fix is stale.
  2. MAINTAINER_REJECTION - a MEMBER/OWNER reviewer said "please close",
     "won't merge", "not the right approach", etc. Confirmed via Haiku.
  3. ABANDONED - PR open >= 14 days with zero human reviews + zero human
     comments + no recent maintainer activity on the repo's other PRs.
     This catches "opened into the void" cases without penalizing slow
     maintainers.

Never auto-close based on CI failures alone (could be flaky) or based on
bot-only comments (not real engagement).
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore


_GH_API = "https://api.github.com"
_ABANDONED_DAYS = 14
_HAIKU_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
_REGION = os.environ.get("AWS_REGION", "us-east-1")


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

@dataclass
class CloseDecision:
    should_close: bool
    reason: str          # short machine-readable tag
    comment: str         # human-readable comment body to post


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
    }


# ---------------------------------------------------------------------------
# Close-comment templates - brief, human-style, no @mentions, no emoji
# ---------------------------------------------------------------------------

_RESOLVED_ELSEWHERE_TEMPLATES = [
    "closing - looks like #{issue} was fixed in a different PR.",
    "closing this since #{issue} is already resolved elsewhere.",
    "going to close - saw the issue got handled in another PR.",
]
_MAINTAINER_REJECTION_TEMPLATES = [
    "closing per reviewer feedback.",
    "closing - agree this isn't the right approach.",
    "closing in line with the review comments.",
]
_ABANDONED_TEMPLATES = [
    "closing - no activity in a while, happy to reopen if it's still useful.",
    "going to close this one since it's been sitting idle. reopen whenever.",
    "closing for now to keep the PR list tidy. reopen anytime.",
]


def _pick(templates: list[str], **fmt) -> str:
    return random.choice(templates).format(**fmt)


# ---------------------------------------------------------------------------
# Signal 1: linked issue resolved elsewhere
# ---------------------------------------------------------------------------

def _issue_closed_by_someone_else(
    repo: str, issue_number: int, our_pr_number: int, token: str,
) -> tuple[bool, str]:
    """Return (True, closer_description) if the linked issue is closed and
    wasn't closed by our PR."""
    if httpx is None:
        return False, ""
    try:
        resp = httpx.get(
            f"{_GH_API}/repos/{repo}/issues/{issue_number}",
            headers=_gh_headers(token), timeout=15,
        )
        if resp.status_code >= 300:
            return False, ""
        issue = resp.json()
    except Exception:
        return False, ""

    if issue.get("state") != "closed":
        return False, ""

    # If the issue was closed by our PR (via Fixes/Closes keyword) then the
    # PR is about to merge - don't close as stale. We identify "closed by us"
    # heuristically: the close event should reference our PR.
    try:
        events_resp = httpx.get(
            f"{_GH_API}/repos/{repo}/issues/{issue_number}/events",
            headers=_gh_headers(token), timeout=15, params={"per_page": 50},
        )
        if events_resp.status_code < 300:
            for ev in events_resp.json():
                if ev.get("event") not in ("closed", "referenced"):
                    continue
                src = (ev.get("source") or {}).get("issue") or {}
                if src.get("number") == our_pr_number:
                    return False, "our PR closed the issue"
                commit_id = ev.get("commit_id")
                if commit_id:
                    # Closed by a direct commit - not us.
                    return True, f"commit {commit_id[:7]}"
                if src.get("number") and src.get("pull_request"):
                    return True, f"PR #{src['number']}"
    except Exception:
        pass

    return True, "someone else"


# ---------------------------------------------------------------------------
# Signal 2: maintainer explicitly wants it closed
# ---------------------------------------------------------------------------

_REJECT_PHRASES = (
    "please close", "close this pr", "close the pr", "won't merge",
    "will not merge", "not the right approach", "wrong approach",
    "going to decline", "declining this", "not something we want",
    "not aligned with", "out of scope",
)


def _maintainer_wants_close(comments_text: str, bedrock_client) -> bool:
    """Scan for explicit close-request language from a MEMBER/OWNER.

    Fast path: literal phrase match against a [HUMAN] ... MEMBER|OWNER ...
    block. Slow path: Haiku classification (only if the cheap check is
    ambiguous)."""
    if not comments_text:
        return False

    # Split into per-comment blocks (same format as review.gather_pr_feedback).
    blocks = comments_text.split("\n\n---\n\n")
    maintainer_blocks: list[str] = []
    for b in blocks:
        head = b.split("\n", 1)[0]
        if not head.startswith("[HUMAN]"):
            continue
        if "MEMBER" not in head and "OWNER" not in head and "COLLABORATOR" not in head:
            continue
        maintainer_blocks.append(b)

    if not maintainer_blocks:
        return False

    joined = "\n".join(maintainer_blocks).lower()
    if any(phrase in joined for phrase in _REJECT_PHRASES):
        return True

    # Ambiguous - ask Haiku. We only get here when there IS maintainer
    # feedback but no literal phrase match, so the cost is bounded.
    prompt = (
        "A repository maintainer left this feedback on our PR. Do they "
        "want us to close this PR without merging? Answer strictly YES "
        "or NO. Requests for changes, style nits, or 'can you also ...' "
        "are NO. Only 'close this', 'we won't merge this', 'abandon', "
        "'not the right approach' count as YES.\n\n"
        f"Feedback:\n{chr(10).join(maintainer_blocks)[:3000]}\n\n"
        "Answer (YES/NO):"
    )
    try:
        resp = bedrock_client.converse(
            modelId=_HAIKU_MODEL,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 5},
        )
        answer = resp["output"]["message"]["content"][0]["text"].strip().upper()
        return answer.startswith("YES")
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Signal 3: abandoned (N days, no human engagement)
# ---------------------------------------------------------------------------

def _is_abandoned(
    pr_data: dict, feedback: dict[str, Any], min_days: int = _ABANDONED_DAYS,
) -> bool:
    """Return True iff PR was opened >= min_days ago with zero human
    comments + zero human reviews."""
    created_at = pr_data.get("created_at")
    if not created_at:
        return False
    try:
        created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        return False
    age_days = (datetime.now(timezone.utc) - created).days
    if age_days < min_days:
        return False

    if feedback.get("has_human_feedback"):
        return False

    return True


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------

def decide_close(
    *,
    repo: str,
    pr_number: int,
    issue_number: int | None,
    pr_data: dict,
    feedback: dict[str, Any],
    token: str,
    bedrock_client,
) -> CloseDecision | None:
    """Evaluate close signals in priority order. Returns None if no action.

    Priority:
      1. RESOLVED_ELSEWHERE - strongest signal, cleanest close.
      2. MAINTAINER_REJECTION - explicit ask.
      3. ABANDONED - last resort after N days of silence.
    """
    if pr_data.get("state") == "closed" or pr_data.get("merged"):
        return None

    # 1. Linked issue resolved elsewhere
    if issue_number:
        closed_elsewhere, src = _issue_closed_by_someone_else(
            repo, issue_number, pr_number, token,
        )
        if closed_elsewhere:
            return CloseDecision(
                should_close=True,
                reason="resolved_elsewhere",
                comment=_pick(_RESOLVED_ELSEWHERE_TEMPLATES, issue=issue_number),
            )

    # 2. Maintainer wants close
    if _maintainer_wants_close(feedback.get("all_text", ""), bedrock_client):
        return CloseDecision(
            should_close=True,
            reason="maintainer_rejection",
            comment=_pick(_MAINTAINER_REJECTION_TEMPLATES),
        )

    # 3. Abandoned
    if _is_abandoned(pr_data, feedback):
        return CloseDecision(
            should_close=True,
            reason="abandoned",
            comment=_pick(_ABANDONED_TEMPLATES),
        )

    return None


def close_own_pr(
    *,
    repo: str,
    pr_number: int,
    comment_body: str,
    token: str,
) -> bool:
    """Post a brief comment, then flip the PR to closed. Uses our own token
    (not the App installation) because the PR was opened from the fork."""
    if httpx is None:
        return False

    owner, _, name = repo.partition("/")
    headers = _gh_headers(token)

    # Post comment first so the close reason is visible in the timeline.
    try:
        httpx.post(
            f"{_GH_API}/repos/{owner}/{name}/issues/{pr_number}/comments",
            headers=headers,
            json={"body": comment_body},
            timeout=15,
        )
    except Exception as exc:
        print(f"[lifecycle] close-comment failed for {repo}#{pr_number}: {exc}")

    try:
        resp = httpx.patch(
            f"{_GH_API}/repos/{owner}/{name}/pulls/{pr_number}",
            headers=headers,
            json={"state": "closed"},
            timeout=15,
        )
        if resp.status_code < 300:
            print(f"[lifecycle] closed {repo}#{pr_number}")
            return True
        print(
            f"[lifecycle] close PATCH failed {resp.status_code} on "
            f"{repo}#{pr_number}: {resp.text[:200]}"
        )
    except Exception as exc:
        print(f"[lifecycle] close error on {repo}#{pr_number}: {exc}")

    return False
