"""Build a private SWE-bench-style dataset from recently merged PRs.

The cutoff is ALWAYS computed from today:
    default_cutoff = date.today() - timedelta(days=30)
    max_cutoff     = date.today() - timedelta(days=60)

This serves two purposes:
    1. Contamination guard. Any PR merged after the model's knowledge cutoff
       can't be memorized. Opus 4.6's cutoff is May 2025; pulling PRs from
       the last 30-60 days (against today) guarantees the model has never
       seen the merged fix.
    2. Freshness. The distribution of bug types shifts fast in active repos;
       training against last-month's PRs means prompt tuning tracks what
       maintainers are fixing *now*.

Each output row follows the SWE-bench format so we can reuse their grader:
    instance_id, repo, base_commit, problem_statement, hints_text,
    patch, test_patch, FAIL_TO_PASS, PASS_TO_PASS
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import typer

_GQL = "https://api.github.com/graphql"
_SEARCH = "https://api.github.com/search/issues"

# GraphQL: hydrate one PR at a time (merge commit, closing issues, files, labels).
# We don't use GraphQL for *discovery* because PRs-ordered-by-merged-at requires
# custom search; REST `search/issues` handles that natively via `merged:>=DATE`.
_HYDRATE = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      number title body mergedAt baseRefName
      additions deletions changedFiles
      mergeCommit { oid }
      closingIssuesReferences(first: 5) {
        nodes { number title body }
      }
      files(first: 40) { nodes { path } }
      labels(first: 20) { nodes { name } }
    }
  }
}
"""


@dataclass
class EvalInstance:
    instance_id: str                  # "<owner>__<name>-<pr#>"
    repo: str
    pr_number: int
    merged_at: str
    base_commit: str                  # parent of the merge commit
    problem_statement: str            # linked-issue body (or PR body as fallback)
    hints_text: str                   # PR body itself, used as a sanity cross-check
    patch: str                        # production-code diff
    test_patch: str                   # test-file diff
    fail_to_pass: list[str]
    pass_to_pass: list[str]
    meta: dict[str, Any]


def default_cutoff(lookback_days: int = 30) -> date:
    return date.today() - timedelta(days=max(1, min(lookback_days, 60)))


def _search_recent_fix_prs(
    repo: str, *, token: str, since: date, limit: int
) -> list[int]:
    """Use REST search to list PR numbers merged after `since`.

    Biases toward 'fix'-in-title since those are the ones we care about for
    bug-fix evals. Falls back to all merged PRs if the first query is empty.
    """
    queries = [
        f"repo:{repo} is:pr is:merged merged:>={since.isoformat()} fix in:title",
        f"repo:{repo} is:pr is:merged merged:>={since.isoformat()}",
    ]
    with httpx.Client(
        timeout=40,
        headers={"Authorization": f"bearer {token}", "User-Agent": "proud-hare"},
    ) as c:
        for q in queries:
            numbers: list[int] = []
            for page in range(1, 4):   # up to ~90 results
                r = c.get(
                    _SEARCH,
                    params={"q": q, "per_page": 30, "page": page, "sort": "updated"},
                )
                if r.status_code != 200:
                    break
                items = r.json().get("items", [])
                if not items:
                    break
                numbers.extend(it["number"] for it in items)
                if len(numbers) >= limit:
                    break
            if numbers:
                return numbers[:limit]
    return []


def _hydrate(repo: str, number: int, *, token: str) -> dict[str, Any] | None:
    owner, _, name = repo.partition("/")
    resp = httpx.post(
        _GQL,
        json={"query": _HYDRATE, "variables": {"owner": owner, "name": name, "number": number}},
        headers={"Authorization": f"bearer {token}"},
        timeout=30,
    )
    if resp.status_code != 200:
        return None
    pr = (resp.json().get("data", {}).get("repository") or {}).get("pullRequest")
    return pr


def fetch_candidates(
    repo: str, *, token: str, since: date, limit: int = 40,
) -> list[dict[str, Any]]:
    numbers = _search_recent_fix_prs(repo, token=token, since=since, limit=limit)
    out: list[dict[str, Any]] = []
    for num in numbers:
        pr = _hydrate(repo, num, token=token)
        if pr and pr.get("mergedAt"):
            out.append(pr)
    return out


# ---------------------------------------------------------------------------
# Splitting the merge diff into (patch, test_patch)
# ---------------------------------------------------------------------------

# Test-ish path heuristics. Intentionally simple so this works across
# Python / TS / Go / Rust / Java layouts.
_TEST_PATH_RE = re.compile(
    r"(^|/)(test[s]?|__tests__|spec|specs)/|"
    r"(^|/)[^/]+\.test\.(js|jsx|ts|tsx|py|go|rs)$|"
    r"(^|/)[^/]+\.spec\.(js|jsx|ts|tsx|py|go|rs)$|"
    r"(^|/)test_[^/]+\.py$|"
    r"(^|/)[^/]+_test\.(go|py)$",
    re.IGNORECASE,
)


def _split_diff(diff: str) -> tuple[str, str]:
    """Split a unified diff into (code_patch, test_patch) by file path."""
    parts: list[str] = []
    current: list[str] = []
    for line in diff.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if current:
                parts.append("".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        parts.append("".join(current))

    code_chunks: list[str] = []
    test_chunks: list[str] = []
    for chunk in parts:
        m = re.search(r"diff --git a/(\S+)", chunk)
        path = m.group(1) if m else ""
        (test_chunks if _TEST_PATH_RE.search(path) else code_chunks).append(chunk)
    return "".join(code_chunks), "".join(test_chunks)


# ---------------------------------------------------------------------------
# Building an instance (needs a shallow clone to get the patch + base_commit)
# ---------------------------------------------------------------------------

def _run(cmd: str, cwd: Path, timeout: int = 120) -> tuple[int, str]:
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def build_instance(repo: str, pr: dict[str, Any], workdir: Path) -> EvalInstance | None:
    """Materialize a single EvalInstance from a PR node."""
    merge_oid = (pr.get("mergeCommit") or {}).get("oid")
    if not merge_oid:
        return None

    repo_dir = workdir / repo.replace("/", "__")
    if not repo_dir.exists():
        rc, tail = _run(
            f"git clone --filter=blob:none https://github.com/{repo}.git {repo_dir}",
            workdir,
            timeout=300,
        )
        if rc != 0:
            return None

    rc, _ = _run(f"git fetch origin {merge_oid}", repo_dir, timeout=120)
    if rc != 0:
        return None

    rc, parent = _run(f"git rev-parse {merge_oid}^1", repo_dir, timeout=10)
    if rc != 0:
        return None
    parent = parent.strip()

    rc, diff = _run(f"git diff {parent} {merge_oid}", repo_dir, timeout=60)
    if rc != 0 or not diff.strip():
        return None

    code_patch, test_patch = _split_diff(diff)
    if not test_patch.strip():
        # Without a test change there is no deterministic FAIL_TO_PASS signal.
        return None

    closing = pr.get("closingIssuesReferences", {}).get("nodes") or []
    problem = closing[0]["body"] if closing and closing[0].get("body") else (pr.get("body") or "")

    return EvalInstance(
        instance_id=f"{repo.replace('/', '__')}-{pr['number']}",
        repo=repo,
        pr_number=pr["number"],
        merged_at=pr["mergedAt"],
        base_commit=parent,
        problem_statement=problem[:8000],
        hints_text=(pr.get("body") or "")[:4000],
        patch=code_patch,
        test_patch=test_patch,
        fail_to_pass=[],   # populated lazily by the grader (hard to infer statically)
        pass_to_pass=[],
        meta={
            "labels": [lbl["name"] for lbl in pr.get("labels", {}).get("nodes", [])],
            "changed_files": pr.get("changedFiles"),
            "additions": pr.get("additions"),
            "deletions": pr.get("deletions"),
            "files": [f["path"] for f in (pr.get("files") or {}).get("nodes", [])],
        },
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

app = typer.Typer(add_completion=False)


@app.command()
def build(
    out: Path = typer.Option(Path("eval/dataset.jsonl")),
    repos_file: Path = typer.Option(Path("config/repos.yaml")),
    lookback_days: int = typer.Option(30, help="Days back from today (max 60)."),
    per_repo_limit: int = typer.Option(3, help="Max instances per repo."),
) -> None:
    """Fetch recent merged PRs from configured repos and write EvalInstances."""
    import yaml

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        typer.echo("GITHUB_TOKEN required", err=True)
        raise typer.Exit(2)

    cfg = yaml.safe_load(repos_file.read_text())
    cutoff = default_cutoff(lookback_days)
    typer.echo(f"[fetch] today={date.today().isoformat()} cutoff={cutoff.isoformat()} "
               f"(lookback={lookback_days}d)", err=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ph-eval-") as tmp:
        tmpdir = Path(tmp)
        count = 0
        with out.open("w") as fh:
            for repo in (r["slug"] for r in cfg["repos"]):
                prs = fetch_candidates(repo, token=token, since=cutoff)
                typer.echo(f"[fetch] {repo}: {len(prs)} merged PRs since cutoff", err=True)
                kept = 0
                for pr in prs:
                    if kept >= per_repo_limit:
                        break
                    inst = build_instance(repo, pr, tmpdir)
                    if inst is None:
                        continue
                    fh.write(json.dumps(asdict(inst)) + "\n")
                    kept += 1
                    count += 1
                typer.echo(f"[fetch] {repo}: kept {kept}", err=True)
        typer.echo(f"[fetch] wrote {count} instances to {out}", err=True)


if __name__ == "__main__":
    app()
