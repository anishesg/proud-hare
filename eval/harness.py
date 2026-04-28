"""Eval loop: replay the agent on recently-merged bugs and score it.

Workflow per instance:

    1. Check out base_commit (the parent of the real merge commit).
    2. Apply only test_patch (so the regression test exists and fails).
    3. Spawn the agent with the issue body as the problem statement.
       The agent produces patch.diff + test_patch.diff + pr_body.md.
    4. Hard signals: run the repo's test command on a fresh clone after
       applying only the agent's test_patch, then after applying both.
       Record pass/fail at each gate.
    5. Soft signals: pass the agent's artifacts through the rubric judge.
    6. Aggregate scores across the set.

The harness is the only place where self-refinement of prompts should happen,
so bot/agent_session.py stays a pure executor.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import typer

from bot.validator import ValidationResult, validate_artifacts
from eval.judge import JudgeReport, judge

app = typer.Typer(add_completion=False)


@dataclass
class InstanceResult:
    instance_id: str
    repo: str
    pr_number: int
    agent_status: str                  # succeeded|gave_up|error
    validation: dict[str, Any] = field(default_factory=dict)
    rubric: dict[str, Any] = field(default_factory=dict)
    overall: float = 0.0
    notes: str = ""


def _run(cmd: str, cwd: Path, timeout: int = 120) -> tuple[int, str]:
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-4000:]


def _write_candidate_json(instance: dict[str, Any], dest: Path) -> None:
    # Shape matches what agent_session.run_agent expects in candidate dict.
    dest.write_text(json.dumps({
        "summary": instance.get("hints_text", "")[:300] or f"PR #{instance['pr_number']}",
        "evidence": instance["problem_statement"],
        "repo": instance["repo"],
        "root_cause": None,
        "risk_level": "medium",
        "metadata": {"scope": "unknown"},
    }))


def run_one(
    instance: dict[str, Any],
    *,
    test_cmd: str,
    artifacts_root: Path,
    max_turns: int = 25,
) -> InstanceResult:
    art_dir = artifacts_root / instance["instance_id"]
    art_dir.mkdir(parents=True, exist_ok=True)

    res = InstanceResult(
        instance_id=instance["instance_id"],
        repo=instance["repo"],
        pr_number=instance["pr_number"],
        agent_status="skipped",
    )

    with tempfile.TemporaryDirectory(prefix="ph-eval-") as tmp:
        repo_dir = Path(tmp) / "repo"
        rc, tail = _run(
            f"git clone --filter=blob:none https://github.com/{instance['repo']}.git {repo_dir}",
            Path(tmp),
            timeout=600,
        )
        if rc != 0:
            res.notes = f"clone failed: {tail[:300]}"
            return res

        # Check out base_commit so the agent sees the repo BEFORE the real fix.
        rc, _ = _run(f"git checkout {instance['base_commit']}", repo_dir, timeout=60)
        if rc != 0:
            res.notes = "checkout base_commit failed"
            return res

        # Put the reference test_patch in place so the agent has a target to
        # make pass. (In production there's no reference; we let the agent
        # write its own test. In eval mode we seed with the gold test so the
        # objective signal is well-defined.)
        ref_test_patch = Path(tmp) / "ref_test.patch"
        ref_test_patch.write_text(instance["test_patch"])
        rc, tail = _run(f"git apply --3way {ref_test_patch}", repo_dir, timeout=60)
        if rc != 0:
            res.notes = f"could not apply reference test_patch: {tail[:300]}"
            return res

        # Spawn the agent as a subprocess. We write a candidate JSON file so
        # the agent sees the issue body but not the merged patch.
        cand_path = Path(tmp) / "candidate.json"
        _write_candidate_json(instance, cand_path)
        cmd = (
            f"python -m bot.agent_session run "
            f"--repo-path {repo_dir} "
            f"--repo-slug {instance['repo']} "
            f"--candidate-s3 {cand_path} "
            f"--issue-number '' "
            f"--run-dir {art_dir} "
            f"--max-turns {max_turns}"
        )
        rc, tail = _run(cmd, Path(tmp), timeout=60 * 60)
        meta_path = art_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            res.agent_status = meta.get("status", "error")
            if res.agent_status != "succeeded":
                res.notes = meta.get("reason") or "agent did not succeed"

    # --- hard signals -------------------------------------------------------
    if res.agent_status == "succeeded":
        vr: ValidationResult = validate_artifacts(
            repo_slug=instance["repo"],
            artifact_dir=art_dir,
            test_cmd=test_cmd,
        )
        res.validation = asdict(vr)
    # --- soft signals -------------------------------------------------------
    patch = (art_dir / "patch.diff").read_text() if (art_dir / "patch.diff").exists() else ""
    testp = (art_dir / "test_patch.diff").read_text() if (art_dir / "test_patch.diff").exists() else ""
    body = (art_dir / "pr_body.md").read_text() if (art_dir / "pr_body.md").exists() else ""
    if patch or testp or body:
        jr: JudgeReport = judge(
            problem_statement=instance["problem_statement"],
            patch=patch,
            test_patch=testp,
            pr_body=body,
            repo=instance["repo"],
        )
        res.rubric = {"scores": jr.scores, "overall": jr.overall, "overall_notes": jr.overall_notes}
        res.overall = jr.overall

    return res


@app.command()
def run(
    dataset: Path = typer.Option(Path("eval/dataset.jsonl")),
    out: Path = typer.Option(Path("eval/results.jsonl")),
    artifacts: Path = typer.Option(Path("eval/artifacts")),
    max_instances: int = typer.Option(25),
    max_turns: int = typer.Option(25),
) -> None:
    """Run the agent over every instance in the dataset and score."""
    import yaml

    cfg = yaml.safe_load(Path("config/repos.yaml").read_text())
    repo_meta = {r["slug"]: r for r in cfg["repos"]}

    artifacts.mkdir(parents=True, exist_ok=True)
    instances = [json.loads(ln) for ln in dataset.read_text().splitlines() if ln.strip()]
    instances = instances[:max_instances]

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for inst in instances:
            test_cmd = repo_meta.get(inst["repo"], {}).get("test_cmd", "echo no-test-cmd")
            typer.echo(f"[eval] {inst['instance_id']}  test_cmd={test_cmd!r}", err=True)
            res = run_one(inst, test_cmd=test_cmd, artifacts_root=artifacts, max_turns=max_turns)
            fh.write(json.dumps(asdict(res)) + "\n")
            fh.flush()
            typer.echo(
                f"[eval] {inst['instance_id']} -> status={res.agent_status} "
                f"overall={res.overall} valid_ok={res.validation.get('ok', False)}",
                err=True,
            )

    _print_summary(out)


def _print_summary(path: Path) -> None:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        typer.echo("[eval] no results", err=True)
        return
    succeeded = sum(1 for r in rows if r["agent_status"] == "succeeded")
    validated = sum(1 for r in rows if (r.get("validation") or {}).get("ok"))
    mean_overall = sum(r.get("overall", 0.0) for r in rows) / len(rows)
    typer.echo("\n=== eval summary ===", err=True)
    typer.echo(f"  instances:       {len(rows)}", err=True)
    typer.echo(f"  agent-succeeded: {succeeded} ({succeeded/len(rows):.0%})", err=True)
    typer.echo(f"  validated-green: {validated} ({validated/len(rows):.0%})", err=True)
    typer.echo(f"  rubric-mean:     {mean_overall:.2f}/5.0", err=True)
    # Per-rubric means.
    by_key: dict[str, list[int]] = {}
    for r in rows:
        for k, v in (r.get("rubric", {}).get("scores") or {}).items():
            by_key.setdefault(k, []).append(int(v.get("score", 0)))
    for k, vals in by_key.items():
        typer.echo(f"    {k:18s} {sum(vals)/max(1,len(vals)):.2f}", err=True)


if __name__ == "__main__":
    app()
