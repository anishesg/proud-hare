"""Self-refinement loop for the agent system prompt.

Generalist by design: the refiner reads per-rubric failure notes across the
whole eval set, proposes prompt edits that address the most common failure
*patterns*, and re-runs. No repo-specific rules are ever encoded.

Convergence:
    * stop when overall mean ≥ target (default 4.0/5.0) and ≥ 70% validated
    * stop after max_iters (default 3)
    * stop if Δ(overall) < 0.1 for two consecutive iters
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import boto3
except ImportError:
    boto3 = None  # type: ignore

import typer

app = typer.Typer(add_completion=False)


REFINER_MODEL = os.environ.get(
    "REFINER_MODEL_ID", "us.anthropic.claude-opus-4-5-20251101-v1:0"
)


REFINER_SYSTEM = """\
You are iterating on the SYSTEM PROMPT of an autonomous bug-fixing coding agent. The agent runs inside a sandbox container with bash + file-edit tools and is driven by Claude Sonnet 4.5 on Bedrock.

You receive:
  * The current system prompt, verbatim.
  * An aggregated eval report: per-rubric mean scores and the lowest-scoring
    items' short failure notes across many repos / languages.
  * A short history of prior prompt diffs and their score deltas.

Your job: propose a REVISED system prompt that addresses the most common, cross-repo failure patterns — NOT any single example. Changes must be:
  * Generalist (no rules scoped to a specific repo, language, or bug class)
  * Additive if possible; only remove text when it is demonstrably misleading
  * Constrained — at most three distinct edits per iteration, because big
    rewrites make it impossible to tell which change helped

Return a single JSON object, no prose:
{
  "rationale": "<≤3 sentences: what pattern you're targeting and why>",
  "revised_prompt": "<full revised system prompt, as a single string>"
}
"""


@dataclass
class Iteration:
    index: int
    mean_overall: float
    validated_pct: float
    prompt: str
    diff_summary: str
    rubric_means: dict[str, float]


def _aggregate(results_path: Path) -> tuple[float, float, dict[str, float], list[str]]:
    rows = [json.loads(l) for l in results_path.read_text().splitlines() if l.strip()]
    if not rows:
        return 0.0, 0.0, {}, []
    mean_overall = sum(r.get("overall", 0.0) for r in rows) / len(rows)
    validated_pct = sum(
        1 for r in rows if (r.get("validation") or {}).get("ok")
    ) / len(rows)
    by_key: dict[str, list[int]] = {}
    notes: dict[str, list[str]] = {}
    for r in rows:
        for k, v in (r.get("rubric", {}).get("scores") or {}).items():
            by_key.setdefault(k, []).append(int(v.get("score", 0)))
            if int(v.get("score", 5)) <= 2 and v.get("notes"):
                notes.setdefault(k, []).append(str(v["notes"])[:200])
    means = {k: sum(v) / max(1, len(v)) for k, v in by_key.items()}
    # Flatten 3-5 worst notes per rubric item.
    flat: list[str] = []
    for k, ns in sorted(notes.items(), key=lambda kv: means.get(kv[0], 5)):
        flat.append(f"[{k}] " + " | ".join(ns[:3]))
    return mean_overall, validated_pct, means, flat


def _propose(current_prompt: str, summary: str) -> tuple[str, str] | None:
    if boto3 is None:
        return None
    client = boto3.client(
        "bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1")
    )
    user = (
        "## Current system prompt\n"
        f"```\n{current_prompt}\n```\n\n"
        "## Aggregated eval signals\n"
        f"{summary}\n"
    )
    try:
        resp = client.converse(
            modelId=REFINER_MODEL,
            system=[{"text": REFINER_SYSTEM}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"temperature": 0.3, "maxTokens": 4000},
        )
        text = resp["output"]["message"]["content"][0]["text"]
    except Exception as exc:  # pylint: disable=broad-except
        typer.echo(f"[refine] proposer failed: {exc}", err=True)
        return None

    # Parse JSON object.
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return str(obj.get("rationale", "")), str(obj.get("revised_prompt", current_prompt))


def _load_current_prompt() -> tuple[Path, str]:
    # The agent's system prompt lives in bot/agent_session.py as a module-level
    # string. To keep refinement safe, the refiner writes to an override file
    # that agent_session.py loads first if present.
    override = Path("prompts/agent_system_prompt.override.md")
    if override.exists():
        return override, override.read_text()
    from bot.agent_session import SYSTEM_PROMPT  # type: ignore
    override.parent.mkdir(parents=True, exist_ok=True)
    override.write_text(SYSTEM_PROMPT)
    return override, SYSTEM_PROMPT


@app.command()
def run(
    dataset: Path = typer.Option(Path("eval/dataset.jsonl")),
    target_overall: float = typer.Option(4.0),
    target_validated_pct: float = typer.Option(0.70),
    max_iters: int = typer.Option(3),
    max_instances: int = typer.Option(15),
    run_dir: Path = typer.Option(Path("eval/refine-runs")),
) -> None:
    """Alternating eval + propose loop. Stops when targets are hit or plateau."""
    run_dir.mkdir(parents=True, exist_ok=True)
    history_file = run_dir / "history.jsonl"
    history: list[Iteration] = []
    prompt_path, current_prompt = _load_current_prompt()

    prev_mean: float | None = None
    stalled = 0
    for i in range(max_iters):
        iter_dir = run_dir / f"iter-{i:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        (iter_dir / "prompt.md").write_text(current_prompt)

        # Run the eval harness against the current override prompt.
        os.environ["PROUD_HARE_SYSTEM_PROMPT_OVERRIDE"] = str(prompt_path)
        results_path = iter_dir / "results.jsonl"
        import subprocess
        subprocess.run(
            [
                "python", "-m", "eval.harness", "run",
                "--dataset", str(dataset),
                "--out", str(results_path),
                "--artifacts", str(iter_dir / "artifacts"),
                "--max-instances", str(max_instances),
            ],
            check=False,
        )

        mean_overall, validated_pct, rubric_means, notes = _aggregate(results_path)
        it = Iteration(
            index=i,
            mean_overall=round(mean_overall, 3),
            validated_pct=round(validated_pct, 3),
            prompt=current_prompt,
            diff_summary="",
            rubric_means={k: round(v, 3) for k, v in rubric_means.items()},
        )
        history.append(it)
        with history_file.open("a") as fh:
            fh.write(json.dumps({
                **{k: getattr(it, k) for k in ("index", "mean_overall", "validated_pct", "rubric_means")},
                "ts": datetime.utcnow().isoformat(),
            }) + "\n")
        typer.echo(
            f"[refine] iter {i}: overall={mean_overall:.2f} validated={validated_pct:.0%}",
            err=True,
        )

        if mean_overall >= target_overall and validated_pct >= target_validated_pct:
            typer.echo("[refine] targets hit; stopping.", err=True)
            break
        if prev_mean is not None and abs(mean_overall - prev_mean) < 0.1:
            stalled += 1
            if stalled >= 2:
                typer.echo("[refine] plateau; stopping.", err=True)
                break
        else:
            stalled = 0
        prev_mean = mean_overall

        # Propose a revised prompt.
        summary = (
            f"mean_overall={mean_overall:.2f}/5.0\n"
            f"validated_pct={validated_pct:.0%}\n"
            + "per-rubric means:\n"
            + "\n".join(f"  {k}: {v:.2f}" for k, v in rubric_means.items())
            + "\n\nworst-scoring notes (≤2/5):\n"
            + "\n".join(f"  - {n}" for n in notes[:12])
        )
        proposal = _propose(current_prompt, summary)
        if proposal is None:
            typer.echo("[refine] no proposal generated; stopping.", err=True)
            break
        rationale, new_prompt = proposal
        typer.echo(f"[refine] rationale: {rationale[:200]}", err=True)
        current_prompt = new_prompt
        prompt_path.write_text(current_prompt)
        (iter_dir / "rationale.md").write_text(rationale)

    # Keep the best prompt.
    best = max(history, key=lambda h: (h.validated_pct, h.mean_overall))
    Path("prompts/agent_system_prompt.best.md").write_text(best.prompt)
    typer.echo(f"[refine] best iter {best.index} overall={best.mean_overall:.2f}", err=True)


if __name__ == "__main__":
    app()
