"""Generalist 7-item rubric judge for bug-fix PR candidates.

All items are language-agnostic: they grade the *shape* of the output, not
whether it matches a specific merged-PR reference. This keeps the eval
useful across Python, TS, Go, Rust.

The objective signals (does the test actually go from fail to pass on a
clean clone) live in bot/validator.py. This judge grades everything else:
minimality, clarity, style-match, PR-body authenticity.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

try:
    import boto3
except ImportError:
    boto3 = None  # type: ignore

_JUDGE_MODEL = os.environ.get(
    "JUDGE_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
)

RUBRIC_ITEMS: list[dict[str, str]] = [
    {
        "key": "test_resolution",
        "name": "Regression test actually tests the bug",
        "desc": "The added test, read in isolation, clearly exercises the behavior described in the problem statement. A reader would be able to tell this is a regression test for THIS bug, not an unrelated addition.",
    },
    {
        "key": "minimality",
        "name": "Diff minimality",
        "desc": "The code patch touches only files semantically related to the root cause. No drive-by renames, whitespace-only edits, unrelated imports, or reformatting.",
    },
    {
        "key": "clarity",
        "name": "Fix logic clarity",
        "desc": "A reviewer with basic familiarity with the project could understand the fix in under two minutes. Variable names, comments (if any), and structure match the surrounding code.",
    },
    {
        "key": "safety",
        "name": "No new risks introduced",
        "desc": "The patch does not silently change behavior outside the bug's scope, does not add unvalidated input paths, does not remove existing guards, and does not introduce obvious concurrency / resource-leak hazards.",
    },
    {
        "key": "style",
        "name": "Matches repo conventions",
        "desc": "Naming, file layout, comment style, and formatting match the codebase the fix is embedded in — not a generic 'textbook' style.",
    },
    {
        "key": "traceability",
        "name": "PR body explains why, not just what",
        "desc": "The PR body identifies the root cause in plain language, not just a restatement of the diff. A maintainer can decide whether to merge from the body alone.",
    },
    {
        "key": "authenticity",
        "name": "Sounds human-authored",
        "desc": "No hedging filler ('It is important to note that...'), no emoji, no em-dashes, no 'This PR introduces...' openers, no 'Overall, this change improves...' closings, no references to AI assistance. Feels like a specific engineer wrote it.",
    },
]


JUDGE_SYSTEM = """\
You are grading a candidate bug-fix pull request against a 7-item rubric. Be strict but fair. Score each item 0-5:
  0 = absent/broken
  1 = seriously flawed
  2 = below standard
  3 = acceptable
  4 = good
  5 = excellent

Return ONLY a JSON object of the form:
{"scores": {"<key>": {"score": <int>, "notes": "<≤1 sentence>"}, ...},
 "overall": <0-5 float>, "overall_notes": "<≤2 sentences>"}

Do not restate the rubric. Do not add preamble. Scores should reflect the provided material only — do NOT reward the candidate for things it did not include."""


def _user_prompt(
    *,
    problem_statement: str,
    patch: str,
    test_patch: str,
    pr_body: str,
    repo: str,
) -> str:
    return (
        f"Repo: {repo}\n\n"
        f"## Problem statement (user-facing issue)\n{problem_statement[:4000]}\n\n"
        f"## Candidate code patch\n```\n{patch[:8000]}\n```\n\n"
        f"## Candidate test patch\n```\n{test_patch[:4000]}\n```\n\n"
        f"## Candidate PR body\n{pr_body[:4000]}\n\n"
        "## Rubric\n"
        + "\n".join(
            f"- **{item['key']}** ({item['name']}): {item['desc']}"
            for item in RUBRIC_ITEMS
        )
    )


@dataclass
class JudgeReport:
    scores: dict[str, dict[str, Any]] = field(default_factory=dict)
    overall: float = 0.0
    overall_notes: str = ""
    raw: str = ""

    def failed_items(self, threshold: int = 3) -> list[str]:
        return [k for k, v in self.scores.items() if v.get("score", 0) < threshold]


def judge(
    *,
    problem_statement: str,
    patch: str,
    test_patch: str,
    pr_body: str,
    repo: str,
    client: Any = None,
) -> JudgeReport:
    if boto3 is None:
        return JudgeReport(raw="boto3 not installed")
    client = client or boto3.client(
        "bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1")
    )

    body = _user_prompt(
        problem_statement=problem_statement,
        patch=patch,
        test_patch=test_patch,
        pr_body=pr_body,
        repo=repo,
    )
    try:
        resp = client.converse(
            modelId=_JUDGE_MODEL,
            system=[{"text": JUDGE_SYSTEM}],
            messages=[{"role": "user", "content": [{"text": body}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 1500},
        )
        raw = resp["output"]["message"]["content"][0]["text"]
    except Exception as exc:  # pylint: disable=broad-except
        return JudgeReport(raw=f"judge call failed: {exc}")

    parsed = _parse(raw)
    if parsed is None:
        return JudgeReport(raw=raw)

    scores = parsed.get("scores", {}) or {}
    # Normalize: some judges put {score, notes} strings inline — coerce.
    clean: dict[str, dict[str, Any]] = {}
    for key in (item["key"] for item in RUBRIC_ITEMS):
        v = scores.get(key, {})
        if isinstance(v, (int, float)):
            clean[key] = {"score": int(v), "notes": ""}
        elif isinstance(v, dict):
            clean[key] = {"score": int(v.get("score", 0)), "notes": str(v.get("notes", ""))}
        else:
            clean[key] = {"score": 0, "notes": ""}

    try:
        overall = float(parsed.get("overall", 0.0))
    except (TypeError, ValueError):
        overall = 0.0

    return JudgeReport(
        scores=clean,
        overall=overall,
        overall_notes=str(parsed.get("overall_notes", ""))[:400],
        raw=raw,
    )


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse(text: str) -> dict | None:
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
