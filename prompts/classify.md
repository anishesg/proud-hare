# Layer 2 — Bedrock Nova Micro classifier prompt

Cheap, fast triage on Amazon Nova Micro via Bedrock Converse API. Score only.

Input fields provided at call time:
- repo
- source (semgrep / issue / churn / etc.)
- file:line (if applicable)
- summary
- evidence snippet (≤ 1500 chars)
- labels (for issue-source candidates: e.g. ["good first issue", "bug"])

Output **one JSON object only**, no prose, no markdown fences:
```
{"confidence": <0.0-1.0>, "reason": "<one sentence>"}
```

Scoring guide:
- 0.9-1.0: maintainer-advertised (`good first issue` / `help wanted`) with clear reproduction, or a semgrep/CodeQL finding with an obvious localized cause.
- 0.7-0.9: `bug` label + recent activity + reproduction steps, or a churn hotspot with a visible correctness concern.
- 0.5-0.7: plausible bug, likely to need back-and-forth with maintainer.
- 0.0-0.5: noisy, style-only, feature request, or requires architectural change.

Reject outright (0.0) if:
- The "bug" is a feature request or docs request.
- Fix would touch >3 files or require API changes.
- Issue has a comment from a maintainer closing the direction ("won't fix", "by design").

Bias upward by +0.1 if labels contain `good first issue` or `help wanted` — these are explicitly advertised.
