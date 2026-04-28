from __future__ import annotations

import json
import os
import re

try:
    import boto3
except ImportError:
    boto3 = None  # type: ignore

from bot.types import Candidate, CandidateKind

# Classifier: Llama 4 Scout 17B (Apr 2025). MoE model with 17B active params,
# strong at JSON-constrained classification. ~$0.17 input / $0.66 output per 1M,
# so at our volume (~6M in / 1.5M out per month) the monthly cost is ~$2 -
# 5x Nova Micro but 11x cheaper than Haiku 4.5, and much more modern than the
# 2024-era Claude 3 Haiku. Classifier mistakes cascade (each false-positive
# burns a full $1+ Fargate session) so the premium is worth it.
_DEFAULT_CLASSIFIER_MODEL = os.environ.get(
    "CLASSIFIER_MODEL_ID", "us.meta.llama4-scout-17b-instruct-v1:0"
)
_REGION = os.environ.get("AWS_REGION", "us-east-1")

# Labels that indicate maintainer-advertised work - +0.1 confidence bump.
_ADVERTISED_LABELS = {
    "good first issue", "help wanted", "up for grabs", "contributor-friendly",
    "easy", "beginner", "starter", "low-hanging fruit", "trivial",
    "documentation", "docs", "typo", "type: bug", "kind/bug",
}


def _classifier_prompt(candidate: Candidate) -> str:
    labels = candidate.metadata.get("labels", []) if candidate.kind == CandidateKind.ISSUE else []
    return (
        "You triage candidate issues for an AUTONOMOUS fixing agent that can only touch "
        "1-4 files and <200 lines of code per fix. Be STRICT. Most issues are NOT suitable.\n\n"
        "HARD REJECTS (set is_bug=false AND confidence <= 0.15):\n"
        "- Feature requests, enhancement requests, or 'it would be nice if...'\n"
        "- Cross-platform ports or adding a new OS/runtime/architecture\n"
        "- New subsystems, new modules, new applications, new plugins, new integrations\n"
        "- Major refactors, architectural decisions, API redesigns\n"
        "- Issues tagged 'enhancement', 'feature', 'proposal', 'discussion', 'rfc', 'question'\n"
        "- Issues asking 'how do I...' or 'is it possible to...'\n"
        "- Issues that require design decisions or stakeholder input\n"
        "- Documentation rewrites (one-word typos are OK, full rewrites are not)\n"
        "- Build-system migrations, CI overhauls, dependency tree changes\n"
        "- Performance work requiring benchmarks / new telemetry\n"
        "- Anything where the fix scope is unclear or touches >4 files\n\n"
        "HIGH CONFIDENCE (set is_bug=true AND confidence >= 0.70):\n"
        "- Concrete bug with reproduction steps and a clear symptom\n"
        "- Typos in user-visible strings, error messages, docstrings\n"
        "- Missing null/undefined checks, off-by-one errors, wrong defaults\n"
        "- Incorrect type hints, missing imports, wrong exception types\n"
        "- Single-function edge-case failures\n"
        "- Regressions identified by commit/version\n\n"
        f"Repo: {candidate.repo}\n"
        f"Source: {candidate.kind.value}\n"
        f"File: {candidate.file_path or '-'}:{candidate.line or '-'}\n"
        f"Labels: {labels}\n"
        f"Summary: {candidate.summary}\n"
        f"Evidence:\n{candidate.evidence[:1500]}\n\n"
        "Return ONLY a JSON object, nothing else:\n"
        '{"is_bug": <bool>, "confidence": <0.0-1.0>, "reason": "<one sentence>"}'
    )


def classify(candidate: Candidate, *, client=None) -> Candidate:
    """Layer 2 classifier on Bedrock Llama-4-Scout.

    Populates candidate.confidence and candidate.classifier_reason.
    If boto3 is missing or the Bedrock call fails, confidence stays 0.0
    so downstream layers drop the candidate. Override the model with the
    CLASSIFIER_MODEL_ID env var.
    """
    if boto3 is None:
        return candidate

    client = client or boto3.client("bedrock-runtime", region_name=_REGION)

    try:
        resp = client.converse(
            modelId=_DEFAULT_CLASSIFIER_MODEL,
            messages=[
                {"role": "user", "content": [{"text": _classifier_prompt(candidate)}]}
            ],
            inferenceConfig={"temperature": 0.0, "maxTokens": 200},
        )
        text = resp["output"]["message"]["content"][0]["text"]
    except Exception:
        return candidate

    parsed = _parse_json_object(text)
    if not parsed:
        return candidate

    try:
        conf = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0

    # Hard reject: if the classifier says this isn't a bug, pin confidence low so
    # the downstream classifier_gate drops it even in target mode.
    is_bug = parsed.get("is_bug")
    if is_bug is False:
        conf = min(conf, 0.15)

    # Maintainer-advertised bump - only applies to real bugs.
    if candidate.kind == CandidateKind.ISSUE and is_bug is not False:
        labels = {str(lbl).lower() for lbl in candidate.metadata.get("labels", [])}
        if labels & _ADVERTISED_LABELS:
            conf = min(1.0, conf + 0.1)

    candidate.confidence = max(0.0, min(1.0, conf))
    reason = str(parsed.get("reason", ""))[:260]
    if is_bug is False:
        reason = f"[not-a-bug] {reason}"
    candidate.classifier_reason = reason
    return candidate


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_object(text: str) -> dict | None:
    m = _JSON_OBJECT_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
