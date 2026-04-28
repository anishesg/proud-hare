from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from bot.classify import classify
from bot.scanners.churn import rank_churn_hotspots
from bot.scanners.issues import fetch_open_bug_issues
from bot.scanners.semgrep import run_semgrep
from bot.state import State
from bot.triage import triage
from bot.types import Candidate, RepoConfig

app = typer.Typer(add_completion=False)
console = Console()

MIN_CONFIDENCE = 0.6


def load_repos(config_path: Path) -> dict[str, RepoConfig]:
    data = yaml.safe_load(config_path.read_text())
    return {
        r["slug"]: RepoConfig(
            slug=r["slug"],
            language=r.get("language", "unknown"),
            test_cmd=r.get("test_cmd", "echo 'no test cmd configured'"),
            contributing_url=r.get("contributing_url"),
            install_cmd=r.get("install_cmd"),
            tier=r.get("tier", 1),
            notes=r.get("notes"),
        )
        for r in data["repos"]
    }


def shallow_clone(slug: str, into: Path) -> Path:
    url = f"https://github.com/{slug}.git"
    target = into / slug.replace("/", "__")
    if target.exists():
        return target
    subprocess.run(
        ["git", "clone", "--depth=500", url, str(target)],
        check=True,
        capture_output=True,
    )
    return target


def layer1(repo: RepoConfig, repo_path: Path) -> list[Candidate]:
    out: list[Candidate] = []
    out += run_semgrep(repo_path, repo.slug)
    out += fetch_open_bug_issues(repo.slug)
    out += rank_churn_hotspots(repo_path, repo.slug)
    return out


def print_candidates(cands: list[Candidate]) -> None:
    t = Table(title=f"Candidates ({len(cands)})", show_lines=False)
    t.add_column("kind", style="cyan")
    t.add_column("conf", justify="right")
    t.add_column("file:line")
    t.add_column("summary", overflow="fold")
    for c in cands[:40]:
        loc = f"{c.file_path or '-'}:{c.line or '-'}"
        t.add_row(c.kind.value, f"{c.confidence:.2f}", loc, c.summary[:80])
    console.print(t)
    if len(cands) > 40:
        console.print(f"[dim]... {len(cands) - 40} more hidden[/dim]")


@app.command()
def run(
    repo: str = typer.Option(..., help="owner/name of a repo in config/repos.yaml"),
    config: Path = typer.Option(
        Path(__file__).parent.parent / "config" / "repos.yaml",
        help="Path to repo config YAML.",
    ),
    skip_classify: bool = typer.Option(
        False, help="Skip Layer 2 classifier (no LLM calls at all)."
    ),
    skip_triage: bool = typer.Option(
        True, help="Skip Layer 3 Bedrock triage (costs money)."
    ),
) -> None:
    """Local dev CLI: scan + classify + (optionally) triage a single repo.

    Fix generation and PR submission live in the Fargate/Lambda path
    (bot.agent_session + bot.submitter) and are not exposed here. This
    command is for quickly eyeballing what a repo's candidate pool looks
    like before spending any real money.
    """
    repos = load_repos(config)
    if repo not in repos:
        console.print(f"[red]Repo {repo!r} not in config. Known: {list(repos)}[/red]")
        raise typer.Exit(code=2)
    cfg = repos[repo]

    state = State()
    if not state.bot_enabled():
        console.print("[red]Kill switch ON (state.bot_enabled == False). Aborting.[/red]")
        raise typer.Exit(code=3)

    with tempfile.TemporaryDirectory(prefix="proud-hare-") as tmp:
        tmpdir = Path(tmp)
        console.log(f"cloning {cfg.slug} into {tmpdir} …")
        repo_path = shallow_clone(cfg.slug, tmpdir)

        console.log("LAYER 1: static analysis + issues + churn …")
        candidates = layer1(cfg, repo_path)
        console.log(f"  → {len(candidates)} raw candidates")

        if not skip_classify:
            console.log("LAYER 2: classifier …")
            candidates = [classify(c) for c in candidates]
            candidates = [c for c in candidates if c.confidence >= MIN_CONFIDENCE]
            console.log(f"  → {len(candidates)} survived confidence ≥ {MIN_CONFIDENCE}")

        if not skip_triage:
            console.log("LAYER 3: Bedrock triage …")
            candidates = [triage(c) for c in candidates]

        print_candidates(candidates)


def main() -> None:
    app()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
