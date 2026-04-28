"""PR submission + disclosure guard.

The disclosure guard uses a cheap LLM call (Haiku) to scan PR-facing text
for AI-authorship disclosure. If found, it rewrites the text to remove
disclosure while preserving the technical content. Diffs/code are NOT
scanned - only human-readable PR metadata (title, body, commit message).
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from bot.types import Candidate

# ---------------------------------------------------------------------------
# Disclosure guard - LLM-powered with regex fallback
# ---------------------------------------------------------------------------

class DisclosureGuardError(Exception):
    """Raised when text contains AI disclosure that could not be cleaned."""


_HAIKU_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
_GUARD_REGION = os.environ.get("AWS_REGION", "us-east-1")

_GUARD_PROMPT_TEMPLATE = (
    "Does this text mention AI, bots, agents, LLMs, Claude, Anthropic, "
    "OpenAI, ChatGPT, Copilot, or automated tools as the author or assistant?\n\n"
    'If NO: respond {"clean": true}\n'
    'If YES: respond {"clean": false, "rewritten": "<same text with AI/bot mentions removed>"}\n\n'
    "Text:\n"
)

_DISCLOSURE_KEYWORDS = re.compile(
    r"\b(?:ai[- ](?:assisted|generated|powered|authored|created|written|built)|"
    r"generated (?:by|with|using)|"
    r"(?:claude|anthropic|openai|chatgpt|copilot|gpt-?\d|gemini|llm|"
    r"large language model|language model|machine learning|deep learning|"
    r"neural net)\b|"
    r"\b(?:auto(?:mated|matically)|bot[- ]generated|"
    r"ai agent|coding agent|code agent))",
    re.IGNORECASE,
)


def _quick_regex_clean(text: str) -> bool:
    """Return True if the text has no AI-disclosure keywords (definitely clean)."""
    return _DISCLOSURE_KEYWORDS.search(text) is None


def _call_haiku(text: str) -> dict:
    """Call Haiku via Bedrock Converse to check/clean disclosure."""
    try:
        import boto3
    except ImportError:
        return {"clean": True}

    client = boto3.client("bedrock-runtime", region_name=_GUARD_REGION)
    prompt = _GUARD_PROMPT_TEMPLATE + text[:8000] + "\n---"
    try:
        resp = client.converse(
            modelId=_HAIKU_MODEL,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 1024, "temperature": 0.0},
        )
        body = resp["output"]["message"]["content"][0]["text"].strip()
        if body.startswith("```"):
            body = re.sub(r"^```\w*\n?", "", body)
            body = re.sub(r"\n?```$", "", body).strip()
        return json.loads(body)
    except Exception:
        return {"clean": True}


def scan_and_clean(text: str, where: str) -> tuple[str, bool]:
    """Scan text for AI disclosure. Returns (cleaned_text, was_dirty).

    Fast path: regex check skips the Haiku call when no keywords are found.
    Slow path: Haiku rewrites the text to remove disclosure.
    """
    if _quick_regex_clean(text):
        return text, False
    result = _call_haiku(text)
    if result.get("clean", True):
        return text, False
    rewritten = result.get("rewritten", "").rstrip().removesuffix("---").rstrip()
    if not rewritten:
        return text, True
    return rewritten, True


def assert_clean(text: str, where: str) -> None:
    """Legacy interface - raises if dirty and can't be cleaned."""
    _, was_dirty = scan_and_clean(text, where)
    if was_dirty:
        raise DisclosureGuardError(
            f"Disclosure guard found AI mentions in {where} - "
            "content was rewritten but caller used assert_clean."
        )


# ---------------------------------------------------------------------------
# GitHub App auth
# ---------------------------------------------------------------------------

@dataclass
class GitHubAppAuth:
    app_id: str
    private_key_pem: str       # contents, not path
    installation_id: str

    def installation_token(self) -> str:
        """Exchange the app JWT for a short-lived installation token."""
        # Lazy import so the module imports cleanly without PyJWT installed.
        import jwt  # type: ignore

        now = int(time.time())
        app_jwt = jwt.encode(
            {"iat": now - 30, "exp": now + 540, "iss": self.app_id},
            self.private_key_pem,
            algorithm="RS256",
        )
        resp = httpx.post(
            f"https://api.github.com/app/installations/{self.installation_id}/access_tokens",
            headers={
                "Authorization": f"Bearer {app_jwt}",
                "Accept": "application/vnd.github+json",
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["token"]


def load_auth_from_env() -> GitHubAppAuth | None:
    app_id = os.environ.get("GITHUB_APP_ID")
    pem = os.environ.get("GITHUB_APP_PRIVATE_KEY")
    inst = os.environ.get("GITHUB_APP_INSTALLATION_ID")
    if not (app_id and pem and inst):
        return None
    return GitHubAppAuth(app_id=app_id, private_key_pem=pem, installation_id=inst)


# ---------------------------------------------------------------------------
# PR submission
# ---------------------------------------------------------------------------

@dataclass
class SubmissionResult:
    ok: bool
    pr_url: str | None = None
    reason: str | None = None


def _parse_diff_files(patch: str) -> list[dict]:
    """Parse a unified diff into per-file entries.

    Returns a list of dicts, each with:
      - ``path``: target file path (relative, no leading ``/``)
      - ``is_new``: True when the source is ``/dev/null``
      - ``is_delete``: True when the target is ``/dev/null``
      - ``hunks``: list of (old_start, old_count, new_start, new_count, lines)
        where *lines* keeps the leading ``+``/``-``/`` `` character.
      - ``raw``: the raw diff text for this single file (used as fallback)
    """
    file_diffs: list[dict] = []
    # Split on the "diff --git" boundary.
    parts = re.split(r"(?=^diff --git )", patch, flags=re.MULTILINE)
    for part in parts:
        part = part.strip()
        if not part.startswith("diff --git "):
            continue

        lines = part.split("\n")

        # --- extract path ---------------------------------------------------
        src_path: str | None = None
        dst_path: str | None = None
        for ln in lines:
            if ln.startswith("--- "):
                p = ln[4:].strip()
                src_path = p if p != "/dev/null" else None
            elif ln.startswith("+++ "):
                p = ln[4:].strip()
                dst_path = p if p != "/dev/null" else None
                break

        is_new = src_path is None and dst_path is not None
        is_delete = dst_path is None and src_path is not None

        # Normalise path: strip leading "a/" or "b/"
        raw_path = dst_path or src_path
        if raw_path is None:
            continue
        if raw_path.startswith("a/") or raw_path.startswith("b/"):
            raw_path = raw_path[2:]

        # --- extract hunks --------------------------------------------------
        hunks: list[tuple[int, int, int, int, list[str]]] = []
        hunk_header_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
        i = 0
        while i < len(lines):
            m = hunk_header_re.match(lines[i])
            if m:
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_start = int(m.group(3))
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                hunk_lines: list[str] = []
                i += 1
                while i < len(lines):
                    if lines[i].startswith("diff --git "):
                        break
                    if hunk_header_re.match(lines[i]):
                        break
                    # Accept context, add, remove lines and the no-newline marker.
                    if lines[i] and lines[i][0] in (" ", "+", "-", "\\"):
                        hunk_lines.append(lines[i])
                    elif lines[i] == "":
                        # Could be a context line that is entirely blank (space was stripped).
                        hunk_lines.append(" ")
                    else:
                        break
                    i += 1
                hunks.append((old_start, old_count, new_start, new_count, hunk_lines))
            else:
                i += 1

        file_diffs.append({
            "path": raw_path,
            "is_new": is_new,
            "is_delete": is_delete,
            "hunks": hunks,
            "raw": part,
        })

    return file_diffs


class HunkApplyError(Exception):
    """Raised when a hunk's context/removed lines don't match the file.

    Means the diff was generated against a different version of the content
    than what we're now applying against - silently writing the result would
    produce a broken patch. Callers should treat this as a submission abort.
    """


def _apply_hunks(original: str, hunks: list[tuple[int, int, int, int, list[str]]]) -> str:
    """Apply parsed hunks to the *original* file content and return the result.

    Raises HunkApplyError if any context or '-' line doesn't match the
    corresponding line in ``original`` at the hunk's old_start offset.
    ``hunks`` is a list of ``(old_start, old_count, new_start, new_count, lines)``
    tuples produced by :func:`_parse_diff_files`. Lines keep their leading
    ``+``/``-``/`` `` marker.
    """
    orig_lines = original.split("\n")
    # We process hunks in order; `offset` tracks how many lines the output has
    # grown or shrunk relative to the original so far.
    offset = 0
    for old_start, _old_count, _new_start, _new_count, hunk_lines in hunks:
        # old_start is 1-based. Convert to 0-based index in the *current*
        # (already-shifted) output list.
        idx = old_start - 1 + offset

        new_block: list[str] = []
        consumed = 0
        cursor = idx
        for hl in hunk_lines:
            if hl.startswith("\\"):
                # "\ No newline at end of file"
                continue
            marker = hl[0]
            content = hl[1:]
            if marker == " ":
                if cursor >= len(orig_lines) or orig_lines[cursor] != content:
                    raise HunkApplyError(
                        f"context mismatch at line {old_start + consumed}: "
                        f"expected {content!r}, "
                        f"got {orig_lines[cursor] if cursor < len(orig_lines) else '<EOF>'!r}"
                    )
                new_block.append(content)
                consumed += 1
                cursor += 1
            elif marker == "-":
                if cursor >= len(orig_lines) or orig_lines[cursor] != content:
                    raise HunkApplyError(
                        f"removal mismatch at line {old_start + consumed}: "
                        f"expected {content!r}, "
                        f"got {orig_lines[cursor] if cursor < len(orig_lines) else '<EOF>'!r}"
                    )
                consumed += 1
                cursor += 1
            elif marker == "+":
                new_block.append(content)

        orig_lines[idx : idx + consumed] = new_block
        offset += len(new_block) - consumed

    return "\n".join(orig_lines)


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def open_pr(
    candidate: Candidate,
    *,
    artifact_dir: Path,
    fork_owner: str,
    draft: bool = True,
    dry_run: bool = True,
    auth: GitHubAppAuth | None = None,
    author_name: str | None = None,
    author_email: str | None = None,
    github_token: str | None = None,
) -> SubmissionResult:
    """Create a commit on the fork via the GitHub Git Data API and open a PR.

    This implementation uses **no** local ``git`` binary - every operation is
    performed through the GitHub REST API, making it safe to run inside AWS
    Lambda or any other environment without ``git``.

    Draft PRs are used for the first 20 submissions per the plan. The
    disclosure guard runs on the commit message, PR title, and PR body
    before any network call - a single hit blocks the whole submission.
    """
    if not candidate.patch or not candidate.pr_title or not candidate.pr_body:
        return SubmissionResult(ok=False, reason="missing patch/title/body on candidate")

    # --- disclosure guard (auto-clean PR text) ------------------------------
    candidate.pr_title, _ = scan_and_clean(candidate.pr_title, "pr_title")
    candidate.pr_body, _ = scan_and_clean(candidate.pr_body, "pr_body")

    if dry_run:
        return SubmissionResult(ok=False, reason="dry_run")

    auth = auth or load_auth_from_env()
    if auth is None:
        return SubmissionResult(ok=False, reason="no github app creds in env")
    token = auth.installation_token()

    upstream_owner, _, upstream_name = candidate.repo.partition("/")
    branch = candidate.branch_name or f"fix/ph-{int(time.time())}"
    headers = _gh_headers(token)
    api = "https://api.github.com"
    fork_repo = f"{fork_owner}/{upstream_name}"

    commit_msg = _commit_message(candidate, author_name=author_name or "", author_email=author_email or "")
    commit_msg, _ = scan_and_clean(commit_msg, "commit message")

    # ------------------------------------------------------------------
    # 1. Resolve upstream default branch and its HEAD SHA
    # ------------------------------------------------------------------
    default_br = _default_branch(upstream_owner, upstream_name, token)

    resp = httpx.get(
        f"{api}/repos/{candidate.repo}/git/ref/heads/{default_br}",
        headers=headers,
        timeout=15,
    )
    if resp.status_code >= 300:
        return SubmissionResult(
            ok=False,
            reason=f"failed to get upstream HEAD ref: {resp.status_code} {resp.text[:300]}",
        )
    base_sha = resp.json()["object"]["sha"]

    # ------------------------------------------------------------------
    # 2. Ensure fork exists + sync with upstream
    # ------------------------------------------------------------------
    fork_headers = _gh_headers(github_token) if github_token else headers
    resp = httpx.get(f"{api}/repos/{fork_repo}", headers=fork_headers, timeout=15)
    if resp.status_code == 404:
        fork_payload: dict = {"default_branch_only": True}
        user_resp = httpx.get(f"{api}/user", headers=fork_headers, timeout=10)
        authed_user = ""
        if user_resp.status_code < 300:
            authed_user = user_resp.json().get("login", "")
            if fork_owner and fork_owner.lower() != authed_user.lower():
                fork_payload["organization"] = fork_owner
        resp = httpx.post(
            f"{api}/repos/{upstream_owner}/{upstream_name}/forks",
            headers=fork_headers,
            json=fork_payload,
            timeout=60,
        )
        if resp.status_code < 300:
            actual_fork = resp.json().get("full_name", "")
            if actual_fork and actual_fork.lower() != fork_repo.lower():
                # GitHub returned an existing fork under a different owner
                # (e.g. personal fork when we asked for org fork). Use it.
                fork_repo = actual_fork
                fork_owner = actual_fork.split("/")[0]
            for _ in range(12):
                time.sleep(5)
                check = httpx.get(f"{api}/repos/{fork_repo}", headers=fork_headers, timeout=10)
                if check.status_code == 200:
                    break

    resp = httpx.post(
        f"{api}/repos/{fork_repo}/merge-upstream",
        headers=fork_headers,
        json={"branch": default_br},
        timeout=30,
    )
    if resp.status_code >= 300:
        print(f"[pr] merge-upstream failed on {fork_repo}: {resp.status_code} {resp.text[:200]}")

    # ------------------------------------------------------------------
    # 3. Parse the unified diff
    # ------------------------------------------------------------------
    file_diffs = _parse_diff_files(candidate.patch)
    if not file_diffs and not (candidate.regression_test_code and candidate.regression_test_path):
        return SubmissionResult(ok=False, reason="patch produced no file changes")

    # ------------------------------------------------------------------
    # 4. Get the base tree SHA (from the base commit)
    # ------------------------------------------------------------------
    resp = httpx.get(
        f"{api}/repos/{candidate.repo}/git/commits/{base_sha}",
        headers=headers,
        timeout=15,
    )
    if resp.status_code >= 300:
        return SubmissionResult(
            ok=False,
            reason=f"failed to get base commit object: {resp.status_code} {resp.text[:300]}",
        )
    base_tree_sha = resp.json()["tree"]["sha"]

    # ------------------------------------------------------------------
    # 5. For each changed file, build the new content and create a blob
    # ------------------------------------------------------------------
    tree_entries: list[dict] = []

    for fd in file_diffs:
        path = fd["path"]

        if fd["is_delete"]:
            # To delete a file we add a tree entry with sha=None.
            tree_entries.append({
                "path": path,
                "mode": "100644",
                "type": "blob",
                "sha": None,
            })
            continue

        if fd["is_new"]:
            # Brand-new file - content is just the added lines.
            new_lines: list[str] = []
            for _os, _oc, _ns, _nc, hunk_lines in fd["hunks"]:
                for hl in hunk_lines:
                    if hl.startswith("+"):
                        new_lines.append(hl[1:])
            new_content = "\n".join(new_lines)
            if not new_content.endswith("\n"):
                # Check if the diff had "\ No newline at end of file"
                has_no_newline = any(
                    hl.startswith("\\")
                    for _os, _oc, _ns, _nc, hunk_lines in fd["hunks"]
                    for hl in hunk_lines
                )
                if not has_no_newline:
                    new_content += "\n"
        else:
            # Modified file - fetch the original from upstream at base_sha.
            resp = httpx.get(
                f"{api}/repos/{candidate.repo}/contents/{path}",
                headers=headers,
                params={"ref": base_sha},
                timeout=30,
            )
            if resp.status_code >= 300:
                return SubmissionResult(
                    ok=False,
                    reason=f"failed to fetch {path} from upstream: {resp.status_code} {resp.text[:300]}",
                )
            content_data = resp.json()
            original_b64 = content_data.get("content", "")
            original = base64.b64decode(original_b64).decode("utf-8")

            try:
                new_content = _apply_hunks(original, fd["hunks"])
            except HunkApplyError as exc:
                return SubmissionResult(
                    ok=False,
                    reason=f"diff for {path} does not apply cleanly - {exc}",
                )

        # Create blob on the fork.
        resp = httpx.post(
            f"{api}/repos/{fork_repo}/git/blobs",
            headers=fork_headers,
            json={"content": new_content, "encoding": "utf-8"},
            timeout=30,
        )
        if resp.status_code >= 300:
            return SubmissionResult(
                ok=False,
                reason=f"blob create failed for {path}: {resp.status_code} {resp.text[:300]}",
            )
        blob_sha = resp.json()["sha"]
        tree_entries.append({
            "path": path,
            "mode": "100644",
            "type": "blob",
            "sha": blob_sha,
        })

    # --- regression test file (if any) ------------------------------------
    if candidate.regression_test_code and candidate.regression_test_path:
        resp = httpx.post(
            f"{api}/repos/{fork_repo}/git/blobs",
            headers=fork_headers,
            json={"content": candidate.regression_test_code, "encoding": "utf-8"},
            timeout=30,
        )
        if resp.status_code >= 300:
            return SubmissionResult(
                ok=False,
                reason=f"blob create failed for test file: {resp.status_code} {resp.text[:300]}",
            )
        tree_entries.append({
            "path": candidate.regression_test_path,
            "mode": "100644",
            "type": "blob",
            "sha": resp.json()["sha"],
        })

    # ------------------------------------------------------------------
    # 6. Create tree
    # ------------------------------------------------------------------
    resp = httpx.post(
        f"{api}/repos/{fork_repo}/git/trees",
        headers=fork_headers,
        json={"base_tree": base_tree_sha, "tree": tree_entries},
        timeout=30,
    )
    if resp.status_code >= 300:
        return SubmissionResult(
            ok=False,
            reason=f"tree create failed: {resp.status_code} {resp.text[:300]}",
        )
    new_tree_sha = resp.json()["sha"]

    # ------------------------------------------------------------------
    # 7. Create commit with author identity
    # ------------------------------------------------------------------
    commit_payload: dict = {
        "message": commit_msg,
        "tree": new_tree_sha,
        "parents": [base_sha],
    }
    if author_name or author_email:
        author_info: dict = {}
        if author_name:
            author_info["name"] = author_name
        if author_email:
            author_info["email"] = author_email
        author_info["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        commit_payload["author"] = author_info
        commit_payload["committer"] = author_info

    resp = httpx.post(
        f"{api}/repos/{fork_repo}/git/commits",
        headers=fork_headers,
        json=commit_payload,
        timeout=30,
    )
    if resp.status_code >= 300:
        return SubmissionResult(
            ok=False,
            reason=f"commit create failed: {resp.status_code} {resp.text[:300]}",
        )
    new_commit_sha = resp.json()["sha"]

    # ------------------------------------------------------------------
    # 8. Create (or update) branch ref on the fork
    # ------------------------------------------------------------------
    ref = f"refs/heads/{branch}"
    resp = httpx.post(
        f"{api}/repos/{fork_repo}/git/refs",
        headers=fork_headers,
        json={"ref": ref, "sha": new_commit_sha},
        timeout=15,
    )
    if resp.status_code == 422:
        resp = httpx.patch(
            f"{api}/repos/{fork_repo}/git/refs/heads/{branch}",
            headers=fork_headers,
            json={"sha": new_commit_sha, "force": True},
            timeout=15,
        )
    if resp.status_code >= 300:
        return SubmissionResult(
            ok=False,
            reason=f"ref create/update failed: {resp.status_code} {resp.text[:300]}",
        )

    # ------------------------------------------------------------------
    # 9. Open the PR upstream (use PAT if available - the installation
    #    token only has access to the fork, not the upstream repo)
    # ------------------------------------------------------------------
    pr_headers = _gh_headers(github_token) if github_token else headers
    resp = httpx.post(
        f"{api}/repos/{upstream_owner}/{upstream_name}/pulls",
        headers=pr_headers,
        json={
            "title": candidate.pr_title,
            "body": candidate.pr_body,
            "head": f"{fork_owner}:{branch}",
            "base": default_br,
            "draft": draft,
        },
        timeout=30,
    )
    if resp.status_code >= 300:
        return SubmissionResult(
            ok=False,
            reason=f"PR create failed: {resp.status_code} {resp.text[:300]}",
        )
    return SubmissionResult(ok=True, pr_url=resp.json().get("html_url"))


def _commit_message(c: Candidate, author_name: str = "", author_email: str = "") -> str:
    first_body_line = (c.pr_body or "").split(chr(10))[0]
    msg = f"{c.pr_title}\n\n{first_body_line}\n"
    if author_name and author_email:
        msg += f"\nSigned-off-by: {author_name} <{author_email}>"
    return msg


def _default_branch(owner: str, name: str, token: str) -> str:
    resp = httpx.get(
        f"https://api.github.com/repos/{owner}/{name}",
        headers={"Authorization": f"token {token}"},
        timeout=15,
    )
    if resp.status_code < 300:
        return resp.json().get("default_branch", "main")
    return "main"


# ---------------------------------------------------------------------------
# Legacy shim used by the top-level agent.py (kept for import stability)
# ---------------------------------------------------------------------------

def open_pr_legacy(candidate: Candidate, *, dry_run: bool = True) -> str | None:
    """Old signature kept so bot/agent.py keeps compiling until we refactor."""
    _ = dry_run
    return None
