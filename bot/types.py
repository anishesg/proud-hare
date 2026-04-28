from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CandidateKind(str, Enum):
    SEMGREP = "semgrep"
    CODEQL = "codeql"
    OSV = "osv"
    LINTER = "linter"
    CHURN = "churn"
    ISSUE = "issue"
    OSS_FUZZ = "oss_fuzz"


@dataclass
class Candidate:
    repo: str
    kind: CandidateKind
    summary: str
    evidence: str
    file_path: str | None = None
    line: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    confidence: float = 0.0
    classifier_reason: str | None = None

    root_cause: str | None = None
    risk_level: str | None = None

    patch: str | None = None
    regression_test_path: str | None = None
    regression_test_code: str | None = None

    pr_title: str | None = None
    pr_body: str | None = None
    branch_name: str | None = None

    validation_passed: bool = False
    discard_reason: str | None = None


@dataclass
class RepoConfig:
    slug: str
    language: str
    test_cmd: str
    contributing_url: str | None = None
    install_cmd: str | None = None
    tier: int = 1
    notes: str | None = None
