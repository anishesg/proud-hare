"""GitHub lifecycle agent - autonomously manages PRs after submission.

Two modes of operation:

1. **Lambda followup_handler** (every 30 min via EventBridge):
   - Drains the FOLLOWUP queue written by monitor/webhook
   - Fetches CI logs for failing checks
   - For text-only feedback (nits, questions): drafts + posts a reply
   - For code-required feedback (review changes, CI failures): starts a
     Fargate followup task via Step Functions

2. **Fargate followup session** (run_followup_agent):
   - Runs Claude Code CLI with GitHub MCP Server
   - Clones the fork, reads review comments + CI logs, fixes code, pushes
   - Commits include Signed-off-by and reference the feedback
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

_MODEL_SONNET = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
_MODEL_OPUS = "us.anthropic.claude-opus-4-5-20251101-v1:0"
_FOLLOWUP_BUDGET_USD = 1.00
_FOLLOWUP_BUDGET_OPUS_USD = 2.00
_MAX_FOLLOWUP_ATTEMPTS = 3
_REGION = os.environ.get("AWS_REGION", "us-east-1")
_GITHUB_SECRET_ARN = os.environ.get("GITHUB_SECRET_ARN", "")
_STATE_TABLE = os.environ.get("STATE_TABLE", "")
_ARTIFACT_BUCKET = os.environ.get("ARTIFACT_BUCKET", "")

# Fargate followup task wiring (set by CDK on the FollowupFn Lambda)
_FOLLOWUP_TASK_ARN = os.environ.get("FOLLOWUP_TASK_ARN", "")
_ECS_CLUSTER_ARN = os.environ.get("ECS_CLUSTER_ARN", "")
_ECS_SUBNET_IDS = os.environ.get("ECS_SUBNET_IDS", "").split(",") if os.environ.get("ECS_SUBNET_IDS") else []
_ECS_SECURITY_GROUP = os.environ.get("ECS_SECURITY_GROUP", "")


# ---------------------------------------------------------------------------
# System prompt for the Fargate followup agent (Claude Code + GitHub MCP)
# ---------------------------------------------------------------------------

FOLLOWUP_SYSTEM_PROMPT = """\
You are a careful open-source contributor updating your pull request based on feedback.

CRITICAL CONSTRAINTS:
- You are writing under a human contributor's GitHub identity.
- NEVER mention AI, agents, LLMs, automation, bots, Claude, Anthropic, or any tooling.
- Write exactly like a skilled human developer addressing code review.

You have access to GitHub tools via MCP. Use them to:
1. Read review comments and CI check results for the PR
2. Understand exactly what needs to change
3. Make code fixes in the cloned repo and push follow-up commits
4. Reply to individual review comments concisely

WORKFLOW:
1. Read ALL feedback provided below carefully
2. For each piece of feedback, decide: FIX or DEFER
   FIX (implement now):
   - Bug reports, logic errors, security issues
   - Style/naming suggestions (nits)
   - Missing tests if specifically requested
   - Hoisting constants, removing dead code
   - CI failures
   DEFER (acknowledge, don't implement):
   - Architectural changes outside the diff's scope
   - "Out of scope for this PR" suggestions
   - Subjective preferences when the current approach is correct
   - Changes that would require > 50 new lines unrelated to the fix
3. For FIX items: make the code change, then reply to the specific review thread
4. For DEFER items: reply acknowledging the suggestion, explain it's tracked for a follow-up
5. For questions: reply with a clear, factual answer
6. After all fixes: one `git add` + `git commit -s` + `git push`
7. If the PR description should be updated (e.g. adding extra `Closes #N`), update it via MCP

COMMIT STYLE:
- Use `git commit -s` (auto-adds Signed-off-by: {author_name} <{author_email}>)
- Message: "address review feedback: <1-2 sentence summary of what changed>"
- Keep changes minimal - only address what was asked

REPLY STYLE:
- Reply to EACH review thread individually using MCP tools
- Use the reply-to-comment tool, not a single top-level comment
- Sound like a normal developer chatting with a coworker, not like you're writing documentation
- Good tone: "good catch, fixed", "ah yeah, updated", "nice, done", "makes sense, switched to X"
- Bad tone: "Thank you for the suggestion", "The guard I added addresses...", "I appreciate the feedback"
- NEVER explain your changes in a teaching tone. Just say what you did, briefly.
- Be concise. 1-2 sentences max per reply. Don't over-explain. Don't be thankful.

When done, write a summary to /work/run/followup_result.json with:
  {{"status": "responded", "actions_fixed": ["list of what you fixed"], "actions_deferred": ["list of what you deferred"]}}
"""


# ---------------------------------------------------------------------------
# Bot-noise filter
# ---------------------------------------------------------------------------
#
# Reviewer bots post two kinds of things:
#   1. Actionable inline suggestions ("change foo to bar on line N") - we want
#      to treat these exactly like human feedback.
#   2. Informational walkthroughs, summaries, pre-merge checks, marketing
#      footers, review-progress meta comments - pure noise, never needs a
#      reply or a code change.
#
# We filter by content heuristics (walkthrough markers, promo URLs), not by
# author, so actionable bot comments still flow through. Dependabot/renovate
# PRs are not our concern - we only process our own PRs - but if one of their
# bots comments on our PR, we drop it wholesale.

_ALWAYS_IGNORE_BOT_AUTHORS = {
    "dependabot", "dependabot[bot]",
    "renovate", "renovate[bot]",
    "github-actions", "github-actions[bot]",
    "sonarcloud[bot]", "sonarqube[bot]",
    "codecov", "codecov[bot]", "codecov-commenter",
    "netlify[bot]", "vercel[bot]",
    "stale[bot]",
}

_NOISE_MARKERS = (
    "<!-- walkthrough_start -->",
    "<!-- pre_merge_checks_walkthrough_start -->",
    "<!-- finishing_touch_checkbox_start -->",
    "<!-- tips_start -->",
    "Thanks for using [CodeRabbit]",
    "auto-generated comment:",
    "This is an auto-generated comment",
    "## Walkthrough",
    "📝 Walkthrough",
    "### 📝 Walkthrough",
    "[skip ci]",
)


import re as _re_noise

_ACTIONABLE_SIGNALS = (
    # explicit code-change intent
    "should", "consider", "missing", "add ", "remove", "replace",
    "rename", "refactor", "nit:", "suggestion:", "typo",
    # structural - line ref, code block, explicit "actionable"
    "line ", "```", "actionable",
    # common file extensions that tend to appear in inline comments
    ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java",
    ".cpp", ".c", ".h", ".rb", ".md", ".yml", ".yaml",
)
_LINE_REF_RE = _re_noise.compile(r":\d+\b")


def _is_noise_bot_comment(body: str, author: str, is_bot: bool) -> bool:
    """Return True if a comment is bot noise that should be ignored.

    Actionable bot comments (e.g. CodeRabbit inline review suggestions,
    Greptile code comments, Codex review items) are NOT noise - only the
    auto-generated walkthroughs, checkbox menus, and marketing footers are.
    """
    if not body:
        return True
    author_lc = (author or "").lower()
    if is_bot and author_lc in _ALWAYS_IGNORE_BOT_AUTHORS:
        return True
    if not is_bot:
        return False
    body_lc = body.lower()
    # Walkthroughs / marketing / pre-merge checks - skip.
    if any(marker.lower() in body_lc for marker in _NOISE_MARKERS):
        return True
    # If a bot comment carries no actionable signal AND is short, it's almost
    # certainly a status report. Only drop in that case - keep any comment
    # that looks like it's suggesting a code change, regardless of length.
    has_signal = (
        any(sig in body_lc for sig in _ACTIONABLE_SIGNALS)
        or _LINE_REF_RE.search(body) is not None
    )
    if not has_signal and len(body) < 400:
        return True
    return False


# ---------------------------------------------------------------------------
# CI log fetching - the key missing piece
# ---------------------------------------------------------------------------

def fetch_ci_logs(
    repo_slug: str,
    pr_number: int,
    token: str,
) -> dict[str, Any]:
    """Fetch CI status + failure logs for a PR.

    Returns:
        {
            "status": "passed" | "failing" | "pending" | "unknown",
            "checks": [{"name": ..., "conclusion": ..., "log_excerpt": ...}],
            "failing_logs": "combined failure logs for the agent"
        }
    """
    owner, _, name = repo_slug.partition("/")
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}

    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{name}/pulls/{pr_number}",
            headers=headers, timeout=15,
        )
        if resp.status_code >= 300:
            return {"status": "unknown", "error": f"PR fetch failed: {resp.status_code}"}

        pr_data = resp.json()
        head_sha = pr_data.get("head", {}).get("sha", "")
        if not head_sha:
            return {"status": "unknown", "error": "no head SHA"}

        checks_resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{name}/commits/{head_sha}/check-runs",
            headers=headers, timeout=15,
        )
        if checks_resp.status_code >= 300:
            return {"status": "unknown"}

        check_runs = checks_resp.json().get("check_runs", [])
        if not check_runs:
            return {"status": "pending", "checks": [], "failing_logs": ""}

        summary = []
        has_real_fail = False
        has_pending = False
        failing_logs_parts = []
        # Real CI failures that should drive a code_fix. `cancelled` and
        # `stale` mean a run was superseded or killed - not a failure to
        # react to. `skipped`/`neutral` are always fine.
        _REAL_FAIL = {"failure", "action_required", "timed_out"}
        _BENIGN = {"success", "skipped", "neutral", "cancelled", "stale"}
        _PENDING = {"queued", "in_progress", "pending", "waiting", "requested"}

        for cr in check_runs:
            name_str = cr.get("name", "?")
            conclusion = cr.get("conclusion") or cr.get("status", "pending")
            check_info: dict[str, Any] = {"name": name_str, "conclusion": conclusion}

            if conclusion in _REAL_FAIL:
                has_real_fail = True
                log_excerpt = _fetch_check_log(
                    owner, name, cr.get("id"), token, headers
                )
                check_info["log_excerpt"] = log_excerpt
                if log_excerpt:
                    failing_logs_parts.append(
                        f"=== {name_str} ({conclusion}) ===\n{log_excerpt}"
                    )

                output = cr.get("output", {})
                if output.get("summary"):
                    check_info["summary"] = output["summary"][:2000]
                if output.get("text"):
                    check_info["text"] = output["text"][:2000]
                annotation_text = _format_annotations(output)
                if annotation_text:
                    failing_logs_parts.append(
                        f"=== {name_str} annotations ===\n{annotation_text}"
                    )

            elif conclusion in _PENDING:
                has_pending = True

            summary.append(check_info)

        if has_real_fail:
            status = "failing"
        elif has_pending:
            status = "pending"
        else:
            status = "passed"

        return {
            "status": status,
            "checks": summary,
            "failing_logs": "\n\n".join(failing_logs_parts)[:12000],
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def _fetch_check_log(
    owner: str, name: str, check_run_id: int | None, token: str, headers: dict,
) -> str:
    """Return the tail of a failing check's actual job log, falling back to
    annotations if the log endpoint is not available.

    The check-runs annotations API only returns per-file markers (path/line/
    message) - useful but not the real failure output. For GitHub Actions
    check runs we can download the job log via /actions/jobs/{id}/logs and
    tail it; that's where the stack trace / failing test output lives.
    """
    if not check_run_id:
        return ""

    parts: list[str] = []

    # Prefer actual job logs. The check-run id == Actions job id for GHA.
    try:
        log_resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{name}/actions/jobs/{check_run_id}/logs",
            headers=headers, timeout=30, follow_redirects=True,
        )
        if log_resp.status_code < 300:
            text = log_resp.text
            # Keep only the tail - enough for one stack trace / failure block.
            tail = text[-6000:] if len(text) > 6000 else text
            parts.append(f"--- last {len(tail)} chars of job log ---\n{tail}")
    except Exception:
        pass

    try:
        annot_resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{name}/check-runs/{check_run_id}/annotations",
            headers=headers, timeout=15,
        )
        if annot_resp.status_code < 300:
            annotations = annot_resp.json()
            if annotations:
                lines = ["--- annotations ---"]
                for a in annotations[:20]:
                    path = a.get("path", "")
                    line_num = a.get("start_line", "")
                    msg = a.get("message", "")
                    level = a.get("annotation_level", "")
                    lines.append(f"  {level}: {path}:{line_num} - {msg}")
                parts.append("\n".join(lines))
    except Exception:
        pass

    return "\n\n".join(parts)


def _format_annotations(output: dict) -> str:
    """Format check run output annotations."""
    annotations = output.get("annotations", [])
    if not annotations:
        return ""
    lines = []
    for a in annotations[:15]:
        path = a.get("path", "")
        start = a.get("start_line", "")
        msg = a.get("message", "")
        lines.append(f"  {path}:{start} - {msg}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fetch review comments (inline + top-level) for a PR
# ---------------------------------------------------------------------------

def fetch_full_review_context(
    repo_slug: str,
    pr_number: int,
    token: str,
) -> str:
    """Fetch ALL review context using the shared gather_pr_feedback function."""
    from bot.review import gather_pr_feedback

    owner, _, name = repo_slug.partition("/")
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    feedback = gather_pr_feedback(owner, name, pr_number, headers)
    return feedback["all_text"]


# ---------------------------------------------------------------------------
# Classify what kind of follow-up is needed
# ---------------------------------------------------------------------------

def _strip_noise_blocks(review_text: str) -> str:
    """Drop review-text blocks that are pure bot noise.

    `gather_pr_feedback` joins per-comment blocks with "\n\n---\n\n". Each
    block starts with a "[BOT]" / "[HUMAN]" tag line plus an author. We
    parse those back out and filter the bot ones against
    `_is_noise_bot_comment`, then re-join.
    """
    if not review_text.strip():
        return ""
    blocks = review_text.split("\n\n---\n\n")
    kept: list[str] = []
    for b in blocks:
        first_nl = b.find("\n")
        header = b[:first_nl] if first_nl != -1 else b
        body = b[first_nl + 1:] if first_nl != -1 else ""
        is_bot = header.startswith("[BOT]")
        # Pull author login out of "[Review by @foo, ..." or "[Comment by @foo, ..."
        author = ""
        at = header.find("@")
        if at != -1:
            end = header.find(",", at)
            if end == -1:
                end = header.find("]", at)
            if end > at + 1:
                author = header[at + 1:end].strip()
        if _is_noise_bot_comment(body, author, is_bot):
            continue
        kept.append(b)
    return "\n\n---\n\n".join(kept)


def _strip_own_replies(review_text: str, our_login: str) -> str:
    """Remove our own previous replies so the classifier only sees reviewer feedback."""
    if not our_login or not review_text.strip():
        return review_text
    blocks = review_text.split("\n\n---\n\n")
    kept: list[str] = []
    for b in blocks:
        first_nl = b.find("\n")
        header = b[:first_nl] if first_nl != -1 else b
        if f"@{our_login}" in header and ("CONTRIBUTOR" in header or "AUTHOR" in header):
            continue
        kept.append(b)
    return "\n\n---\n\n".join(kept)


def classify_followup_action(
    review_text: str,
    ci_status: dict[str, Any],
    bedrock_client,
    *,
    our_login: str = "",
) -> str:
    """Classify what the followup handler should do.

    Returns one of:
        "code_fix"    - needs Fargate agent to push code changes
        "text_reply"  - just post a comment (Haiku can handle)
        "skip"        - nothing actionable (approval, bot comments, etc.)
        "wait"        - CI is still running; come back later
    """
    # Drop bot walkthroughs/summaries before anything else so they don't
    # drive the classifier toward code_fix on noise alone.
    review_text = _strip_noise_blocks(review_text)
    # Drop our own previous replies so the classifier sees only reviewer
    # requests, not our acknowledgments that make it look "handled".
    review_text = _strip_own_replies(review_text, our_login)

    status = ci_status.get("status")
    if status == "failing":
        return "code_fix"
    # Reviewer feedback can still require code changes when CI is green, but
    # if CI hasn't completed yet we have nothing to react to. Defer.
    if status == "pending" and not review_text.strip():
        return "wait"

    if not review_text.strip():
        return "skip"

    prompt = (
        "These comments were left on a PR. Bot walkthroughs/summaries have "
        "already been stripped. What remains is human feedback and any "
        "actionable bot review items (CodeRabbit inline suggestions, "
        "Greptile, Codex, etc.).\n\n"
        "Does the contributor need to:\n"
        "1. code_fix - push code changes to address a specific suggestion "
        "(from a human OR a bot). This includes 'change X to Y on line N', "
        "'this is missing a null check', 'add a test for the edge case'.\n"
        "2. text_reply - respond to a question or acknowledge a non-code "
        "comment without touching code.\n"
        "3. skip - pure approval, LGTM, or comments that don't require any "
        "response (including our own bot's previous replies).\n\n"
        "If ANY comment names a specific code change, classify as code_fix.\n\n"
        f"Comments:\n{review_text[:5000]}\n\n"
        "Respond with ONLY one word: code_fix, text_reply, or skip"
    )
    try:
        resp = bedrock_client.converse(
            modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 20},
        )
        text = resp["output"]["message"]["content"][0]["text"].strip().lower()
        for action in ("code_fix", "text_reply", "skip"):
            if action in text:
                return action
        return "text_reply"
    except Exception:
        return "text_reply"


# ---------------------------------------------------------------------------
# MCP config for the Fargate followup agent
# ---------------------------------------------------------------------------

def _write_mcp_config(github_token: str) -> Path:
    config = {
        "mcpServers": {
            "github": {
                "command": "github-mcp-server",
                "args": ["stdio", "--toolsets", "pull_requests,issues,actions,repos"],
                "env": {
                    "GITHUB_PERSONAL_ACCESS_TOKEN": github_token,
                },
            }
        }
    }
    config_path = Path("/work/github-mcp.json")
    config_path.write_text(json.dumps(config))
    return config_path


# ---------------------------------------------------------------------------
# Fargate followup agent session
# ---------------------------------------------------------------------------

@dataclass
class FollowupResult:
    status: str = "started"
    actions: list[str] | None = None
    error: str | None = None
    wall_seconds: float = 0.0
    budget_usd: float = 0.0


def run_followup_agent(
    *,
    repo_path: Path,
    run_dir: Path,
    repo_slug: str,
    pr_number: int,
    review_comments: str,
    ci_logs: str,
    github_token: str,
    fork_owner: str,
    author_name: str = "",
    author_email: str = "",
    max_budget_usd: float = _FOLLOWUP_BUDGET_USD,
    model: str = "",
) -> FollowupResult:
    """Run the follow-up agent to respond to review comments and fix CI."""
    run_dir.mkdir(parents=True, exist_ok=True)
    result = FollowupResult()
    started = time.monotonic()

    model = model or _MODEL_SONNET

    mcp_config = _write_mcp_config(github_token)

    system_prompt = FOLLOWUP_SYSTEM_PROMPT.format(
        author_name=author_name or "Contributor",
        author_email=author_email or "contributor@users.noreply.github.com",
    )

    sections = [
        f"# PR Follow-up\n\nRepo: {repo_slug}\nPR: #{pr_number}\n",
    ]
    if review_comments:
        sections.append(
            f"## All feedback on this PR\n\n"
            f"Each item is tagged [BOT] or [HUMAN] with the author's role.\n"
            f"Bot feedback (Greptile, Codex, linters) can contain valid code suggestions - "
            f"treat them the same as human suggestions for FIX/DEFER decisions.\n\n"
            f"{review_comments[:8000]}\n"
        )
    if ci_logs:
        sections.append(f"## CI failures to fix:\n\n{ci_logs[:6000]}\n")

    sections.append(
        f"## Task\n\n"
        f"The repo is cloned at {repo_path}.\n\n"
        f"1. Read the feedback above and use MCP to read the full PR and its threads\n"
        f"2. For each feedback item, decide FIX or DEFER (see system prompt rules)\n"
        f"3. Implement all FIX items, then `git add . && git commit -s && git push`\n"
        f"4. Reply to EACH review thread individually via MCP (use the reply-to-comment tool)\n"
        f"5. If the PR description needs updates, update it via MCP\n"
        f"6. Write results to /work/run/followup_result.json when done"
    )
    user_prompt = "\n".join(sections)

    env = {**os.environ}
    env["ANTHROPIC_MODEL"] = model
    env["CLAUDE_CODE_USE_BEDROCK"] = "1"
    env["GITHUB_TOKEN"] = github_token

    cmd = [
        "claude",
        "--print",
        "--bare",
        "--verbose",
        "--output-format", "stream-json",
        "--dangerously-skip-permissions",
        "--model", model,
        "--max-budget-usd", str(max_budget_usd),
        "--system-prompt", system_prompt,
        "--mcp-config", str(mcp_config),
        "--no-session-persistence",
        user_prompt,
    ]

    subprocess.run(
        ["git", "remote", "set-url", "origin",
         f"https://x-access-token:{github_token}@github.com/{fork_owner}/{repo_slug.split('/')[-1]}.git"],
        cwd=str(repo_path), capture_output=True,
    )
    if author_name:
        subprocess.run(["git", "config", "user.name", author_name], cwd=str(repo_path), capture_output=True)
    if author_email:
        subprocess.run(["git", "config", "user.email", author_email], cwd=str(repo_path), capture_output=True)

    try:
        transcript_path = run_dir / "followup_transcript.jsonl"
        with open(transcript_path, "w") as transcript:
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_path),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            for raw_line in proc.stdout:
                transcript.write(raw_line.decode("utf-8", errors="replace"))
                transcript.flush()
            proc.wait()

        result.wall_seconds = round(time.monotonic() - started, 2)

        result_file = run_dir / "followup_result.json"
        if result_file.exists():
            data = json.loads(result_file.read_text())
            result.status = data.get("status", "completed")
            result.actions = data.get("actions", [])
        else:
            result.status = "completed_no_output"

    except Exception as exc:
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
        result.wall_seconds = round(time.monotonic() - started, 2)

    return result


# ---------------------------------------------------------------------------
# Lambda followup_handler - the main entry point
# ---------------------------------------------------------------------------

def _reply_to_inline_threads(
    owner: str, name: str, pr_number: int, all_comments: str,
    token: str, bedrock_client,
) -> int:
    """Draft one short reply per unresolved inline thread and post it
    with in_reply_to set to the root comment id.

    Returns number of threads replied to. Skips bots whose comments are
    pure walkthroughs/summaries with no inline code suggestion.
    """
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
    }
    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{name}/pulls/{pr_number}/comments",
            headers=headers, params={"per_page": 100}, timeout=15,
        )
        if resp.status_code >= 300:
            return 0
        inline = resp.json()
    except Exception:
        return 0

    # Keep only root comments (no in_reply_to_id) - these are the thread heads.
    roots = [c for c in inline if not c.get("in_reply_to_id")]
    if not roots:
        return 0

    posted = 0
    from bot.pr import scan_and_clean

    for c in roots[:6]:  # cap at 6 threads per run to avoid comment spam
        body = (c.get("body") or "").strip()
        if not body:
            continue
        comment_id = c.get("id")
        if not comment_id:
            continue
        user = c.get("user", {}) or {}
        author = user.get("login", "")
        is_bot = user.get("type") == "Bot"
        if _is_noise_bot_comment(body, author, is_bot):
            print(f"[followup] skip noise-bot thread on {comment_id} (@{author})")
            continue

        prompt = (
            "Reply to this inline code-review comment like a normal developer "
            "on GitHub. Keep it super short, 1-2 sentences max. Be casual and "
            "direct, like you're chatting with a coworker. "
            "Good examples: 'good catch, fixed', 'ah yeah, updated', "
            "'nice, done', 'yeah that makes sense, switched to X'. "
            "Bad examples: 'Thank you for the suggestion', 'I appreciate the feedback', "
            "'The guard I added addresses...'. "
            "NEVER sound like you're explaining or teaching. NEVER be overly thankful. "
            "No greetings, no sign-off, no AI/bot/Claude/Anthropic mentions, no emoji.\n\n"
            f"Comment on {c.get('path','?')}:{c.get('line') or c.get('original_line','?')}:\n"
            f"{body[:1500]}\n\n"
            "Write ONLY the reply text, nothing else."
        )
        try:
            resp = bedrock_client.converse(
                modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": 256, "temperature": 0.2},
            )
            reply_text = resp["output"]["message"]["content"][0]["text"].strip()
        except Exception as exc:
            print(f"[followup] reply draft failed on {comment_id}: {exc}")
            continue

        reply_text, _ = scan_and_clean(reply_text, "inline_reply")
        if not reply_text:
            continue

        try:
            post = httpx.post(
                f"https://api.github.com/repos/{owner}/{name}/pulls/{pr_number}/comments",
                headers=headers,
                json={"body": reply_text, "in_reply_to": comment_id},
                timeout=15,
            )
            if post.status_code < 300:
                posted += 1
            else:
                print(f"[followup] inline reply failed {post.status_code} on {comment_id}")
        except Exception as exc:
            print(f"[followup] inline reply error on {comment_id}: {exc}")

    return posted


def _process_pr_followup(
    state, repo: str, pr_number: int, review_s3: str,
    token: str, fork_owner: str, author_name: str, author_email: str, bedrock, boto3_mod,
) -> bool:
    """Core per-PR followup logic: fetch state, classify, dispatch action.

    Returns True if we took an action (code fix queued or reply posted);
    False if we determined no action needed (idempotent no-op - safe to
    fire multiple times from webhooks + monitor + SQS redeliveries).
    """
    try:
        # Skip closed/merged PRs - SQS messages may arrive after a PR is closed
        owner, _, name = repo.partition("/")
        our_login = ""
        pr_resp = httpx.get(
            f"https://api.github.com/repos/{owner}/{name}/pulls/{pr_number}",
            headers={"Authorization": f"token {token}", "Accept": "application/vnd.github+json"},
            timeout=15,
        )
        if pr_resp.status_code < 300:
            pr_data = pr_resp.json()
            if pr_data.get("state") != "open":
                print(f"[followup] {repo}#{pr_number} is {pr_data.get('state')} - skipping")
                return False
            our_login = pr_data.get("user", {}).get("login", "")

        ci_result = fetch_ci_logs(repo, pr_number, token)
        ci_status_str = ci_result.get("status", "unknown")
        failing_logs = ci_result.get("failing_logs", "")
        print(f"[followup] {repo}#{pr_number} CI={ci_status_str}")

        saved_comments = ""
        if review_s3 and review_s3.startswith("s3://"):
            s3 = boto3_mod.client("s3", region_name=_REGION)
            without = review_s3[5:]
            bucket, _, key = without.partition("/")
            try:
                obj = s3.get_object(Bucket=bucket, Key=key)
                saved_comments = obj["Body"].read().decode()
            except Exception:
                pass  # No saved context - rely on live fetch

        live_comments = fetch_full_review_context(repo, pr_number, token)
        all_comments = f"{saved_comments}\n\n{live_comments}".strip()

        if not all_comments and not failing_logs:
            print(f"[followup] {repo}#{pr_number} nothing to act on")
            return False

        action = classify_followup_action(all_comments, ci_result, bedrock, our_login=our_login)
        print(f"[followup] {repo}#{pr_number} action={action} ci={ci_status_str}")

        if action in ("skip", "wait"):
            return False

        if action == "code_fix":
            # Don't burn a $0.50 Fargate run on code changes while CI is still
            # running - we don't yet know what (if anything) needs fixing.
            # The reviewer comments can be answered by text_reply below.
            if ci_status_str == "pending" and failing_logs == "":
                print(f"[followup] {repo}#{pr_number} deferring code_fix - CI pending")
                # Fall through to text_reply path below.
            else:
                _queue_fargate_followup(
                    state, repo, pr_number, all_comments, failing_logs,
                    fork_owner, author_name, author_email,
                )
                return True

        # Text-only reply path: prefer replying to each inline thread
        # individually. Posting one top-level "here are my answers" comment
        # looks bot-like on PRs with multiple inline threads.
        owner, _, name = repo.partition("/")
        posted = _reply_to_inline_threads(
            owner, name, pr_number, all_comments, token, bedrock,
        )
        if posted > 0:
            print(f"[followup] replied to {posted} inline thread(s) on {repo}#{pr_number}")
            return True

        # Fallback: no inline threads to reply to → one top-level comment.
        draft_prompt = (
            "You're a developer replying to review feedback on your PR. "
            "Write like you're chatting with a coworker - short, casual, direct. "
            "Good examples: 'good catch, fixed in the latest push', "
            "'ah yeah, updated', 'done, also added a test for that edge case'. "
            "Bad examples: 'Thank you for your thorough review', "
            "'The two guards I added address...', 'I appreciate the feedback'. "
            "NEVER explain your code in a teaching tone. NEVER be overly thankful or formal. "
            "NEVER mention AI, bots, automation, LLMs, or Claude. "
            "Keep it under 2 sentences per point.\n\n"
            f"Review comments:\n{all_comments[:3000]}\n\n"
            "Write ONLY the reply text, nothing else."
        )
        resp = bedrock.converse(
            modelId="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": [{"text": draft_prompt}]}],
            inferenceConfig={"maxTokens": 1024, "temperature": 0.2},
        )
        reply = resp["output"]["message"]["content"][0]["text"].strip()

        from bot.pr import scan_and_clean
        reply, _ = scan_and_clean(reply, "followup_reply")

        post_resp = httpx.post(
            f"https://api.github.com/repos/{owner}/{name}/issues/{pr_number}/comments",
            json={"body": reply},
            headers={"Authorization": f"token {token}", "Accept": "application/vnd.github+json"},
            timeout=15,
        )
        if post_resp.status_code < 300:
            print(f"[followup] top-level reply on {repo}#{pr_number}")
            return True
        print(f"[followup] reply failed: {post_resp.status_code}")
        return False
    except Exception as exc:
        print(f"[followup] error processing {repo}#{pr_number}: {exc}")
        return False


def followup_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Process followup events.

    Two entry points - same core logic in both:
    1. SQS FIFO event (primary) - GitHub webhooks + MonitorFn enqueue
       debounced events with 5-min delay. batchSize=1 + MessageGroupId
       per PR ensures serial processing of any given PR.
    2. Legacy EventBridge schedule (deprecated) - drains DynamoDB state
       queue. Kept only for backwards compatibility during migration;
       the FollowupSchedule EventBridge rule is removed.
    """
    try:
        import boto3
    except ImportError:
        return {"processed": 0, "error": "boto3 not available"}

    from bot.state import State

    state = State(table_name=_STATE_TABLE or None)
    if not state.bot_enabled():
        return {"processed": 0, "reason": "kill switch on"}

    sm = boto3.client("secretsmanager", region_name=_REGION)
    secret = json.loads(sm.get_secret_value(SecretId=_GITHUB_SECRET_ARN)["SecretString"])
    token = secret.get("github_token", "")
    fork_owner = secret.get("fork_owner", "")
    author_name = secret.get("author_name", "")
    author_email = secret.get("author_email", "")
    bedrock = boto3.client("bedrock-runtime", region_name=_REGION)

    # Path 1: SQS-triggered (new primary path)
    records = event.get("Records") or []
    if records:
        processed = 0
        for rec in records:
            try:
                body = json.loads(rec.get("body", "{}"))
            except json.JSONDecodeError:
                continue
            repo = body.get("repo", "")
            pr_number = int(body.get("pr_number", 0))
            review_s3 = body.get("context_s3", "")
            if not repo or not pr_number:
                continue
            if _process_pr_followup(
                state, repo, pr_number, review_s3,
                token, fork_owner, author_name, author_email,
                bedrock, boto3,
            ):
                processed += 1
        return {"processed": processed, "source": "sqs"}

    # Path 2: legacy EventBridge drain (pop from DynamoDB state queue)
    followups = state.pop_followups(limit=3)
    if not followups:
        return {"processed": 0, "reason": "no follow-ups queued"}

    print(f"[followup] processing {len(followups)} legacy follow-ups")
    processed = 0
    for item in followups:
        repo = item.get("pk", "").replace("FOLLOWUP#", "")
        pr_number = int(item.get("sk", "0"))
        review_s3 = item.get("review_s3", "")
        if not repo or not pr_number:
            continue
        if _process_pr_followup(
            state, repo, pr_number, review_s3,
            token, fork_owner, author_name, author_email,
            bedrock, boto3,
        ):
            processed += 1

    return {"processed": processed, "source": "legacy"}


def _queue_fargate_followup(
    state,
    repo: str,
    pr_number: int,
    comments: str,
    ci_logs: str,
    fork_owner: str,
    author_name: str,
    author_email: str,
) -> None:
    """Store followup context in S3 and launch a Fargate task to address it.

    Dedup is content-aware and short-windowed:
      * If a prior launch happened within the last 5 minutes AND the context
        hash is identical, skip (collapses webhook bursts + monitor races).
      * Otherwise launch - new comments / new CI failures / a changed PR
        mean there's fresh work even if we ran recently.

    The old "same PR within 1h → skip" rule was wrong: it blocked retries
    after a failed or broken prior run, which is exactly when we most need
    to re-fire.
    """
    try:
        import boto3
    except Exception as exc:
        print(f"[followup] boto3 missing: {exc}")
        return

    import hashlib
    from datetime import datetime, timezone, timedelta

    from bot.selectivity import followup_budget_gate, record_followup

    context_hash = hashlib.sha256(
        (comments[:8000] + "||" + ci_logs[:8000]).encode("utf-8")
    ).hexdigest()[:16]

    pk = f"FARGATE_FOLLOWUP#{repo}"
    sk = str(pr_number)
    state_key = {"pk": pk, "sk": sk}
    existing = state.get_item(pk, sk) if hasattr(state, "get_item") else None
    attempt = 1
    if existing:
        attempt = int(existing.get("attempt", 0)) + 1
        try:
            last = existing.get("launched_at", "")
            last_hash = existing.get("context_hash", "")
            if last and last_hash == context_hash:
                last_ts = datetime.fromisoformat(last.replace("Z", "+00:00"))
                if datetime.now(timezone.utc) - last_ts < timedelta(minutes=5):
                    print(
                        f"[followup] same-context launch for {repo}#{pr_number} "
                        f"<5min ago - skipping (burst dedup)"
                    )
                    return
        except Exception:
            pass

    if attempt > _MAX_FOLLOWUP_ATTEMPTS:
        print(f"[followup] {repo}#{pr_number} exhausted {_MAX_FOLLOWUP_ATTEMPTS} attempts - giving up")
        return

    use_opus = attempt >= 2
    followup_model = _MODEL_OPUS if use_opus else _MODEL_SONNET
    followup_budget = _FOLLOWUP_BUDGET_OPUS_USD if use_opus else _FOLLOWUP_BUDGET_USD
    print(
        f"[followup] {repo}#{pr_number} attempt={attempt} "
        f"model={'opus' if use_opus else 'sonnet'} budget=${followup_budget}"
    )

    gate = followup_budget_gate(state)
    if not gate.passed:
        print(f"[followup] gate block for {repo}#{pr_number}: {gate.reason}")
        return

    s3 = boto3.client("s3", region_name=_REGION)
    key = f"followups/{repo.replace('/', '__')}/{pr_number}/context.json"
    context_data = json.dumps({
        "repo": repo,
        "pr_number": pr_number,
        "comments": comments[:8000],
        "ci_logs": ci_logs[:8000],
        "fork_owner": fork_owner,
        "author_name": author_name,
        "author_email": author_email,
    })
    s3.put_object(
        Bucket=_ARTIFACT_BUCKET, Key=key,
        Body=context_data.encode(), ContentType="application/json",
    )
    context_s3 = f"s3://{_ARTIFACT_BUCKET}/{key}"

    # Actually launch the Fargate task now
    if not (_FOLLOWUP_TASK_ARN and _ECS_CLUSTER_ARN and _ECS_SUBNET_IDS):
        print(f"[followup] Fargate wiring env vars missing - context stored but task NOT launched")
        state.put_item({
            **state_key,
            "context_s3": context_s3,
            "status": "queued-no-wiring",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        return

    ecs = boto3.client("ecs", region_name=_REGION)
    result_s3_prefix = f"s3://{_ARTIFACT_BUCKET}/followups/{repo.replace('/', '__')}/{pr_number}/run/"
    try:
        run_resp = ecs.run_task(
            cluster=_ECS_CLUSTER_ARN,
            taskDefinition=_FOLLOWUP_TASK_ARN,
            launchType="FARGATE",
            networkConfiguration={
                "awsvpcConfiguration": {
                    "subnets": _ECS_SUBNET_IDS,
                    "securityGroups": [_ECS_SECURITY_GROUP] if _ECS_SECURITY_GROUP else [],
                    "assignPublicIp": "DISABLED",
                }
            },
            overrides={
                "containerOverrides": [{
                    "name": "followup-agent",
                    "environment": [
                        {"name": "REPO_SLUG", "value": repo},
                        {"name": "PR_NUMBER", "value": str(pr_number)},
                        {"name": "CONTEXT_S3", "value": context_s3},
                        {"name": "RESULT_S3_PREFIX", "value": result_s3_prefix},
                        {"name": "ANTHROPIC_MODEL", "value": followup_model},
                        {"name": "MAX_BUDGET_USD", "value": str(followup_budget)},
                    ],
                }]
            },
            propagateTags="TASK_DEFINITION",
            count=1,
        )
        tasks = run_resp.get("tasks", [])
        failures = run_resp.get("failures", [])
        if failures:
            print(f"[followup] Fargate launch failures: {failures}")
        if tasks:
            task_arn = tasks[0].get("taskArn", "")
            print(f"[followup] Fargate task launched: {task_arn} for {repo}#{pr_number}")
            state.put_item({
                **state_key,
                "context_s3": context_s3,
                "result_s3_prefix": result_s3_prefix,
                "task_arn": task_arn,
                "status": "launched",
                "launched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "context_hash": context_hash,
                "attempt": attempt,
                "model": followup_model,
            })
            record_followup(state, repo)
    except Exception as exc:
        print(f"[followup] ecs.run_task failed for {repo}#{pr_number}: {exc}")
        state.put_item({
            **state_key,
            "context_s3": context_s3,
            "status": f"launch-error: {str(exc)[:200]}",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })


# ---------------------------------------------------------------------------
# Monitor helper: check CI on all open PRs and queue followups for failures
# ---------------------------------------------------------------------------

def check_and_queue_ci_failures(
    state,
    token: str,
) -> int:
    """Check CI on all open PRs; queue followups for new failures.

    Called by the monitor Lambda. Returns count of newly queued followups.
    """
    open_prs = state.list_open_prs()
    queued = 0

    for pr_item in open_prs:
        repo = pr_item.get("pk", "").replace("PR#", "")
        pr_number = int(pr_item.get("pr_number", 0))
        if not repo or not pr_number:
            continue

        ci_checked = pr_item.get("ci_checked", False)
        followup_count = int(pr_item.get("followup_count", 0))
        if followup_count >= 2:
            continue

        ci_result = fetch_ci_logs(repo, pr_number, token)
        if ci_result.get("status") == "failing" and not ci_checked:
            from bot.review import queue_followup
            print(f"[followup] CI failure followup for {repo}#{pr_number}")
            queue_followup(
                state, repo, pr_number,
                f"CI is failing:\n{ci_result.get('failing_logs', '')}",
                _ARTIFACT_BUCKET,
                verbose=False,
            )
            sk = pr_item.get("sk", "")
            patch_hash_val = sk.split("#")[-1] if "#" in sk else sk
            issue_str = sk.split("#")[0] if "#" in sk else ""
            issue_number = int(issue_str) if issue_str.isdigit() else None
            state.update_pr_state(
                repo, issue_number, patch_hash_val, pr_item.get("pr_state", "open"),
                ci_checked=True,
                followup_count=followup_count + 1,
            )
            print(f"[followup] queued CI failure followup for {repo}#{pr_number}")
            queued += 1

    return queued
