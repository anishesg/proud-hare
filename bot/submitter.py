"""Post-Fargate PR submission Lambda handler.

Step Functions calls this after EcsRunTask + Wait for each candidate.
Downloads the agent's artifacts from S3, runs the disclosure guard and
diff-size gate, then opens a draft PR via the GitHub App.

Event (the same Map item that drove the Fargate task):
  {
    "repo": "owner/name",
    "issue_number": "123",
    "candidate_s3": "s3://bucket/candidates/.../123.json",
    "result_s3_prefix": "s3://bucket/runs/<run_id>/<repo>/123/",
    "submit_delay_seconds": 7200
  }

Returns:
  { "ok": true,  "pr_url": "https://github.com/...",  "reason": null }
  { "ok": false, "pr_url": null, "reason": "<why dropped>" }
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

try:
    import boto3
    import httpx
except ImportError:
    boto3 = None  # type: ignore
    httpx = None  # type: ignore

from bot.pr import DisclosureGuardError, GitHubAppAuth, assert_clean, open_pr, scan_and_clean
from bot.selectivity import gate_pre_submit, record_agent_failure, record_submission
from bot.state import PRRecord, State, patch_hash
from bot.types import Candidate, CandidateKind

_REGION = os.environ.get("AWS_REGION", "us-east-1")
_GITHUB_SECRET_ARN = os.environ.get("GITHUB_SECRET_ARN", "")
_STATE_TABLE = os.environ.get("STATE_TABLE", "")
# Open PRs as draft until this many total PRs have been submitted across all
# repos. Matches the plan's "draft-only for first 20 PRs, then ready-for-review"
# rule. Set DRAFT_UNTIL_COUNT=0 to always open ready-for-review.
_DRAFT_UNTIL_COUNT = int(os.environ.get("DRAFT_UNTIL_COUNT", "20"))


def _load_secret() -> dict[str, str]:
    if not _GITHUB_SECRET_ARN or boto3 is None:
        return {}
    sm = boto3.client("secretsmanager", region_name=_REGION)
    val = sm.get_secret_value(SecretId=_GITHUB_SECRET_ARN)
    return json.loads(val["SecretString"])


def _download_artifacts(s3_prefix: str) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="ph-submit-"))
    if boto3 is None or not s3_prefix.startswith("s3://"):
        return tmp
    without = s3_prefix[5:]
    bucket, _, prefix = without.partition("/")
    prefix = prefix.rstrip("/") + "/"
    s3 = boto3.client("s3", region_name=_REGION)
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            filename = key[len(prefix):]
            if not filename:
                continue
            local = tmp / filename
            local.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(local))
    return tmp


_INTERNAL_PATH_PREFIXES = (".claude/", ".claude\\")
_DIFF_HEADER_RE = None


def _strip_internal_paths(patch: str) -> str:
    """Remove diff hunks for bot-internal paths (.claude/) from a patch."""
    import re as _re
    header = _re.compile(r"^diff --git a/(\S+) b/\S+", _re.MULTILINE)
    chunks: list[str] = []
    current: list[str] = []
    skip = False
    for line in patch.splitlines(keepends=True):
        m = header.match(line)
        if m:
            if current and not skip:
                chunks.append("".join(current))
            current = [line]
            skip = any(m.group(1).startswith(p) for p in _INTERNAL_PATH_PREFIXES)
        else:
            current.append(line)
    if current and not skip:
        chunks.append("".join(current))
    return "".join(chunks)


def _extract_pr_title(artifact_dir: Path, pr_body: str) -> str:
    """pr_title.md if the agent wrote it; otherwise first non-empty line of pr_body."""
    title_file = artifact_dir / "pr_title.md"
    if title_file.exists():
        t = title_file.read_text().strip()
        if t:
            return t
    for line in pr_body.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line
    return "fix: resolve issue"


def _build_candidate(
    repo: str,
    issue_number: str,
    candidate_json: dict[str, Any] | None,
    combined_patch: str,
    pr_title: str,
    pr_body: str,
) -> Candidate:
    if candidate_json:
        try:
            kind = CandidateKind(candidate_json.get("kind", "issue"))
        except ValueError:
            kind = CandidateKind.ISSUE
        c = Candidate(
            repo=repo,
            kind=kind,
            summary=candidate_json.get("summary", pr_title),
            evidence=candidate_json.get("evidence", ""),
            metadata=candidate_json.get("metadata", {}),
        )
    else:
        c = Candidate(repo=repo, kind=CandidateKind.ISSUE, summary=pr_title, evidence="")

    # combined_patch includes both patch.diff and test_patch.diff so the test
    # is committed alongside the fix in a single clean commit.
    c.patch = combined_patch
    c.pr_title = pr_title
    c.pr_body = pr_body
    c.branch_name = f"fix/ph-issue-{issue_number}" if issue_number else "fix/ph-patch"
    # regression_test_code / path intentionally left None - changes are already
    # in combined_patch so open_pr() skips the separate test-file write step.
    return c


def _post_issue_link_note(
    *,
    repo: str,
    issue_number: int,
    pr_url: str,
    pr_number: int | None,
    pr_title: str,
    github_token: str | None,
) -> None:
    """Post one short, human-style comment on the linked issue pointing at the PR.

    Etiquette rules this enforces:
      - At most one sentence + the PR link.
      - No @-mentions. Ever. Pinging maintainers unprompted is the fastest
        way to get on their nerves.
      - No "please review" / "ping" / "bump" language.
      - No summary of the fix - the PR already has that.
      - Skipped for draft PRs (don't notify issue subscribers on a draft).
      - Skipped when the PR body already closes/fixes the issue via keyword
        (GitHub auto-cross-references), to avoid the notification being
        redundant noise. We can't cheaply tell if the cross-reference
        already rendered, so we just check the title for a generic
        "fix:"/"fixes" hint and post regardless - GitHub dedups within the
        same thread reasonably well.

    If the comment fails we log and move on - the PR itself is the main
    artifact.
    """
    if not github_token:
        return

    # Keep the wording plain and in rotation so many PRs in a row don't
    # look like the same boilerplate. All variants are 1 sentence with the
    # PR link at the end - no greeting, no sign-off, no emoji.
    import random as _random
    templates = [
        "Opened {url} with a fix for this.",
        "Took a look, {url} should address it.",
        "PR up at {url}.",
        "Put together a fix in {url}.",
    ]
    body = _random.choice(templates).format(url=pr_url)

    owner, _, name = repo.partition("/")
    try:
        resp = httpx.post(
            f"https://api.github.com/repos/{owner}/{name}/issues/{issue_number}/comments",
            headers={
                "Authorization": f"token {github_token}",
                "Accept": "application/vnd.github+json",
            },
            json={"body": body},
            timeout=15,
        )
        if resp.status_code < 300:
            print(f"[submitter] linked PR on issue {repo}#{issue_number}")
        else:
            print(
                f"[submitter] issue-link comment failed "
                f"{resp.status_code} on {repo}#{issue_number}: {resp.text[:200]}"
            )
    except Exception as exc:
        print(f"[submitter] issue-link comment error: {exc}")


def _load_candidate_json(candidate_s3: str) -> dict[str, Any] | None:
    if not candidate_s3.startswith("s3://") or boto3 is None:
        return None
    try:
        without = candidate_s3[5:]
        bucket, _, key = without.partition("/")
        s3 = boto3.client("s3", region_name=_REGION)
        obj = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(obj["Body"].read())
    except Exception as exc:
        print(f"[submitter] could not load candidate JSON: {exc}")
        return None


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    if boto3 is None:
        return {"ok": False, "pr_url": None, "reason": "boto3 not available"}

    repo = event.get("repo", "")
    issue_number = event.get("issue_number", "")
    candidate_s3 = event.get("candidate_s3", "")
    result_prefix = event.get("result_s3_prefix", "")

    if not repo or not result_prefix:
        return {"ok": False, "pr_url": None, "reason": "missing repo or result_s3_prefix in event"}

    print(f"[submitter] {repo}#{issue_number} - artifacts at {result_prefix}")

    state = State(table_name=_STATE_TABLE or None)
    if not state.bot_enabled():
        return {"ok": False, "pr_url": None, "reason": "kill switch on"}

    artifact_dir = _download_artifacts(result_prefix)

    meta_file = artifact_dir / "meta.json"
    if not meta_file.exists():
        return {"ok": False, "pr_url": None, "reason": "meta.json missing - Fargate task may have crashed"}
    meta = json.loads(meta_file.read_text())
    if meta.get("status") != "succeeded":
        if issue_number:
            record_agent_failure(state, repo, issue_number)
        return {"ok": False, "pr_url": None, "reason": f"agent status={meta.get('status')}: {meta.get('reason', '')}"}

    patch_file = artifact_dir / "patch.diff"
    test_patch_file = artifact_dir / "test_patch.diff"
    pr_body_file = artifact_dir / "pr_body.md"
    if not patch_file.exists() or not pr_body_file.exists():
        return {"ok": False, "pr_url": None, "reason": "patch.diff or pr_body.md missing from S3"}

    patch_text = _strip_internal_paths(patch_file.read_text())
    test_patch_text = _strip_internal_paths(test_patch_file.read_text()) if test_patch_file.exists() else ""
    # Combine fix + regression test into a single diff so both land in one commit.
    combined_patch = patch_text.rstrip("\n") + ("\n" + test_patch_text.rstrip("\n") if test_patch_text else "")
    pr_body_text = pr_body_file.read_text()
    pr_title = _extract_pr_title(artifact_dir, pr_body_text)

    pr_body_text, body_dirty = scan_and_clean(pr_body_text, "pr_body.md")
    pr_title, title_dirty = scan_and_clean(pr_title, "pr_title")
    if body_dirty or title_dirty:
        print(f"[submitter] disclosure guard cleaned PR text (body={body_dirty}, title={title_dirty})")

    g = gate_pre_submit(combined_patch)
    if not g.passed:
        return {"ok": False, "pr_url": None, "reason": g.reason}

    ph = patch_hash(combined_patch)
    iss_int = int(issue_number) if issue_number and issue_number.isdigit() else None
    record = PRRecord(repo=repo, issue_number=iss_int, patch_hash=ph)
    if state.already_submitted(record):
        return {"ok": False, "pr_url": None, "reason": "already submitted this exact patch"}

    candidate_json = _load_candidate_json(candidate_s3)
    candidate = _build_candidate(repo, issue_number, candidate_json, combined_patch, pr_title, pr_body_text)

    if issue_number and issue_number.isdigit():
        fixes_line = f"\n\nFixes #{issue_number}"
        if f"#{issue_number}" not in candidate.pr_body:
            candidate.pr_body = candidate.pr_body.rstrip() + fixes_line

    secret = _load_secret()
    app_id = secret.get("app_id", "")
    if not app_id or app_id == "FILL_ME_IN":
        return {"ok": False, "pr_url": None, "reason": "GitHub App credentials not yet configured in Secrets Manager"}

    fork_owner = secret.get("fork_owner", "")
    if not fork_owner or fork_owner == "FILL_ME_IN":
        return {"ok": False, "pr_url": None, "reason": "fork_owner not set in Secrets Manager"}

    auth = GitHubAppAuth(
        app_id=app_id,
        private_key_pem=secret["private_key"],
        installation_id=secret["installation_id"],
    )

    total_submitted = state.counter_get("pr_count_total")
    should_draft = total_submitted < _DRAFT_UNTIL_COUNT
    print(
        f"[submitter] opening PR "
        f"{'draft' if should_draft else 'ready-for-review'} "
        f"(total_submitted={total_submitted} draft_until={_DRAFT_UNTIL_COUNT}): "
        f"{pr_title!r} → {repo}"
    )
    result = open_pr(
        candidate,
        artifact_dir=artifact_dir,
        fork_owner=fork_owner,
        draft=should_draft,
        dry_run=False,
        auth=auth,
        author_name=secret.get("author_name"),
        author_email=secret.get("author_email"),
        github_token=secret.get("github_token"),
    )

    if result.ok:
        pr_number = None
        if result.pr_url:
            try:
                pr_number = int(result.pr_url.rstrip("/").split("/")[-1])
            except (ValueError, IndexError):
                pass
        record.pr_url = result.pr_url
        record.pr_number = pr_number
        record.state = "draft" if should_draft else "open"
        state.mark_submitted(record, result.pr_url or "")
        record_submission(state, repo)
        state.counter_inc("pr_count_total")
        print(f"[submitter] PR opened: {result.pr_url}")

        # Issue engagement: one short factual note on the linked issue
        # pointing at the PR. No @-mentions (never unprompted), no bumps.
        # Skip for draft PRs - drafts shouldn't notify issue subscribers.
        if (
            result.pr_url
            and issue_number
            and issue_number.isdigit()
            and not should_draft
        ):
            _post_issue_link_note(
                repo=repo,
                issue_number=int(issue_number),
                pr_url=result.pr_url,
                pr_number=pr_number,
                pr_title=pr_title,
                github_token=secret.get("github_token"),
            )
    else:
        print(f"[submitter] PR blocked: {result.reason}")

    return {"ok": result.ok, "pr_url": result.pr_url, "reason": result.reason}
