from __future__ import annotations

import json
import os

try:
    import boto3
except ImportError:
    boto3 = None  # type: ignore

from bot.types import Candidate

# If BEDROCK_PROMPT_ROUTER_ARN is set, use that (Haiku 4.5 <-> Sonnet 4.6 router).
# Otherwise fall back to Haiku 4.5 cross-region inference profile directly.
_ROUTER_ENV = "BEDROCK_PROMPT_ROUTER_ARN"
_DEFAULT_TRIAGE_MODEL = os.environ.get(
    "TRIAGE_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
)
_REGION = os.environ.get("AWS_REGION", "us-east-1")


def triage(candidate: Candidate, *, client=None) -> Candidate:
    """Layer 3: Bedrock Intelligent Prompt Routing triage (Haiku ↔ Sonnet).

    Populates candidate.root_cause and candidate.risk_level.
    """
    if boto3 is None:
        return candidate

    client = client or boto3.client("bedrock-runtime", region_name=_REGION)
    model_id = os.environ.get(_ROUTER_ENV) or _DEFAULT_TRIAGE_MODEL

    try:
        resp = client.converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": _triage_prompt(candidate)}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 600},
        )
        text = resp["output"]["message"]["content"][0]["text"]
    except Exception:
        return candidate

    parsed = _try_parse(text)
    if parsed:
        candidate.root_cause = parsed.get("root_cause")
        candidate.risk_level = parsed.get("risk_level")
        candidate.metadata["scope"] = parsed.get("scope", "")
        candidate.metadata["is_feature_request"] = bool(parsed.get("is_feature_request", False))
        if parsed.get("is_feature_request") is True:
            reason = parsed.get("infeasible_reason") or "feature request"
            candidate.discard_reason = f"triage: feature-request ({reason})"
        elif parsed.get("fix_feasible") is False:
            reason = parsed.get("infeasible_reason") or "fix_feasible=false"
            candidate.discard_reason = f"triage: {reason}"
    return candidate


def _triage_prompt(c: Candidate) -> str:
    return (
        "You are a senior engineer triaging a candidate bug for fix-worthiness by an "
        "AUTONOMOUS agent. The agent can touch AT MOST 4 files / 200 lines per fix. "
        "Be ruthless. When in doubt, set fix_feasible=false.\n\n"
        "Set fix_feasible=FALSE if ANY of:\n"
        "  - This is a feature request or enhancement (not a reported defect)\n"
        "  - Cross-platform port / new OS / new runtime support\n"
        "  - New subsystem, module, app, plugin, or integration from scratch\n"
        "  - Major refactor, architectural redesign, API redesign\n"
        "  - Fix scope spans >4 files or >200 LOC\n"
        "  - Requires design decisions, stakeholder input, or product direction\n"
        "  - Requires running specific hardware / external services to reproduce\n"
        "  - Tagged discussion / question / rfc / proposal\n"
        "  - Root cause is genuinely unclear from the evidence provided\n\n"
        "Set fix_feasible=TRUE only if you could name a specific function or file "
        "and describe the patch in 1-2 sentences.\n\n"
        f"Repo: {c.repo}\n"
        f"Source: {c.kind.value}\n"
        f"File: {c.file_path}:{c.line}\n"
        f"Summary: {c.summary}\n"
        f"Labels: {c.metadata.get('labels', [])}\n"
        f"Prior classifier: confidence={c.confidence}, reason={c.classifier_reason}\n"
        f"Evidence:\n{c.evidence[:3000]}\n\n"
        "Return ONLY JSON:\n"
        '{"is_feature_request": <bool>, '
        '"root_cause": "<1-2 sentences>", '
        '"risk_level": "low|medium|high", '
        '"fix_feasible": <bool>, '
        '"infeasible_reason": "<one phrase, if fix_feasible=false>", '
        '"scope": "<files/functions the fix touches>"}'
    )


def _try_parse(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
