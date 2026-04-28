"""Pre-submit safety net.

Runs OUTSIDE the agent container, on a fresh clean clone, to verify the
three artifacts produced by the agent actually do what they claim:

    1. On main, the repo's test suite is green.
    2. With only test_patch.diff applied, the regression test FAILS.
    3. With patch.diff + test_patch.diff applied, the regression test PASSES
       and the rest of the suite stays green.

This catches agent sessions that cheated (skipped the test, mocked the wrong
thing, or wrote a test that passes regardless of the fix).
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ValidationResult:
    ok: bool
    failure_stage: str | None = None       # clean|test-only|patched
    failure_detail: str | None = None
    baseline_duration_s: float = 0.0
    patched_duration_s: float = 0.0


def _run(cmd: str, cwd: Path, timeout: int) -> tuple[int, str]:
    p = subprocess.run(
        cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout
    )
    tail = (p.stdout[-2000:] if p.stdout else "") + (p.stderr[-2000:] if p.stderr else "")
    return p.returncode, tail


def _apply(diff: Path, repo: Path) -> tuple[bool, str]:
    # --index applies to both the index and the working tree; --3way lets us
    # tolerate tiny context drift that shows up when the repo has advanced.
    rc, tail = _run(f"git apply --index --3way {diff}", repo, timeout=60)
    return rc == 0, tail


def _reset(repo: Path) -> None:
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo, check=False, capture_output=True)
    subprocess.run(["git", "clean", "-fdx"], cwd=repo, check=False, capture_output=True)


def validate_artifacts(
    *,
    repo_slug: str,
    artifact_dir: Path,
    test_cmd: str,
    full_suite_cmd: str | None = None,
    baseline_timeout: int = 900,
    patched_timeout: int = 900,
) -> ValidationResult:
    """Clone the repo fresh and run all three gates."""
    import time as _t

    patch = artifact_dir / "patch.diff"
    test_patch = artifact_dir / "test_patch.diff"
    if not patch.exists() or not test_patch.exists():
        return ValidationResult(
            ok=False, failure_stage="setup", failure_detail="missing artifacts"
        )

    with tempfile.TemporaryDirectory(prefix="ph-validate-") as tmp:
        repo = Path(tmp) / "repo"
        rc, tail = _run(
            f"git clone --depth=500 https://github.com/{repo_slug}.git {repo}",
            Path(tmp),
            timeout=300,
        )
        if rc != 0:
            return ValidationResult(
                ok=False, failure_stage="setup", failure_detail=f"clone failed: {tail[:400]}"
            )

        # --- Gate 1: baseline green on main ---------------------------------
        t0 = _t.monotonic()
        rc, tail = _run(test_cmd, repo, timeout=baseline_timeout)
        baseline_duration = _t.monotonic() - t0
        if rc != 0:
            return ValidationResult(
                ok=False,
                failure_stage="clean",
                failure_detail=f"baseline test suite fails on main: {tail[-600:]}",
                baseline_duration_s=baseline_duration,
            )

        # --- Gate 2: regression test fails with ONLY test_patch applied ------
        ok, tail = _apply(test_patch, repo)
        if not ok:
            return ValidationResult(
                ok=False,
                failure_stage="test-only",
                failure_detail=f"could not apply test_patch: {tail[-400:]}",
            )
        rc, tail = _run(test_cmd, repo, timeout=baseline_timeout)
        if rc == 0:
            return ValidationResult(
                ok=False,
                failure_stage="test-only",
                failure_detail="regression test passes on main (test doesn't actually test the bug)",
            )

        # --- Gate 3: both applied, regression test passes, suite green -------
        ok, tail = _apply(patch, repo)
        if not ok:
            return ValidationResult(
                ok=False,
                failure_stage="patched",
                failure_detail=f"could not apply patch: {tail[-400:]}",
            )
        t0 = _t.monotonic()
        rc, tail = _run(full_suite_cmd or test_cmd, repo, timeout=patched_timeout)
        patched_duration = _t.monotonic() - t0
        if rc != 0:
            return ValidationResult(
                ok=False,
                failure_stage="patched",
                failure_detail=f"patched test run fails: {tail[-800:]}",
                baseline_duration_s=baseline_duration,
                patched_duration_s=patched_duration,
            )

        _reset(repo)
        return ValidationResult(
            ok=True,
            baseline_duration_s=baseline_duration,
            patched_duration_s=patched_duration,
        )
