"""In-container agent session - drives Claude Code CLI against a cloned repo.

Instead of manually managing the agent loop via the SDK's query() function,
we invoke the Claude Code CLI in --print mode. The CLI handles context
compaction, prompt caching, turn management, and budget enforcement natively.

Outputs written to --run-dir, which the entrypoint uploads to S3:

    run-dir/
        transcript.jsonl     # streamed JSON from the CLI
        patch.diff           # final unified diff
        test_patch.diff      # diff adding the regression test
        pr_body.md           # drafted PR body
        pr_title.md          # single-line PR title
        meta.json            # status, turn count, cost, failure reason
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import typer

from bot.pr import DisclosureGuardError, scan_and_clean

_MODEL_SONNET = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
_MODEL_OPUS = "us.anthropic.claude-opus-4-5-20251101-v1:0"
_DEFAULT_BUDGET_USD = 1.00

app = typer.Typer(add_completion=False)


SYSTEM_PROMPT = """\
You are a senior open-source contributor fixing a real bug in a public repository.

# Identity
You write under a human contributor's GitHub identity. NEVER mention AI, agents, LLMs, automation, bots, Claude, Anthropic, or any tooling anywhere. Write as a skilled human developer would.

# How the pipeline works
A dollar budget caps this session (see user message). When you exit, the orchestrator runs `git diff HEAD` and packages the result into a PR automatically. You do NOT need to write patch.diff or test_patch.diff yourself - just modify the right source files with Edit/Write. The orchestrator will construct the diff for you.

What you DO write to /work/run/:
  pr_body.md   - 3-8 sentence PR description, plain human prose, ends with `Fixes #<N>`
  pr_title.md  - single-line imperative PR title

Write these only once you have actually edited source files. Do NOT write `# WIP`, `# TODO`, or any placeholder content anywhere - ever. A placeholder means the run failed.

# Core loop
Your job is: (1) identify the file and function, (2) apply the minimal fix with Edit/Write, (3) optionally add one regression test, (4) write pr_body.md + pr_title.md, (5) stop.

A guardrail watchdog monitors your progress. If you spend many turns reading without editing, it will terminate the session. Spend your budget on writing, not exploring.

# Efficiency rules (these save money and are required)
- READ THE RESEARCH BRIEFING FIRST (if present) - it usually names the file and function. Start there. Do not independently re-derive what the briefing already says.
- Grep/Glob before Read. Read a file only when you know why.
- Never cat/read the same file twice. Never rerun a grep with the same query.
- Never run build/test dependency installs unless the repo's test infra is already working out of the box.
- Max 3 files changed per fix. Max 200 changed lines. Do not refactor, reformat, or touch unrelated code.
- If your first fix strategy fails twice, switch. If three strategies fail, write pr_body.md explaining the partial investigation + stop (orchestrator will detect empty diff and discard cleanly).

# PR body rules
- Plain, factual, human voice. No "This PR introduces...", no "Overall, this change...", no em-dashes.
- Reference the specific file/function/line. State the root cause in one sentence. State the fix in one sentence.
- End with `Fixes #<issue_number>` on its own line.
- No attribution lines, no disclosure, no tool names.
- If the repo's PR template contains task-list checkboxes (lines starting with `- [ ]`), leave every box UNCHECKED. Never tick:
  - "I have replied to and resolved all bot review conversations"
  - "I have tested this on a live/staging environment"
  - "All CI checks pass"
  - "I have reviewed my own code"
  Those claims are false on a fresh PR. Only check boxes that describe the PR's content (e.g. "Bug fix", "Scope: Integrations") when they genuinely apply.

When your source edits are done and pr_body.md + pr_title.md are written, stop immediately.
"""


USER_TEMPLATE = """\
# Target bug

Repo: {repo_slug}
{issue_section}

## Triage context (use this, don't re-derive)

Root cause hypothesis: {root_cause}
Risk level: {risk_level}
Scope hint: {scope}
{research_section}{pr_guidelines_section}
## Budget

Budget cap: **${max_budget_usd:.2f}** (dollar-capped, no turn limit). A watchdog will terminate the session if you loop or over-explore.

## What to do

1. Read the research briefing above (if any) - it names the file you need.
2. Edit the source files with the minimal fix.
3. (Optional) Add one regression test if test infra is trivially available.
4. Write `/work/run/pr_body.md` and `/work/run/pr_title.md`.
5. Stop.

Do NOT write `/work/run/patch.diff` or `/work/run/test_patch.diff` - the orchestrator builds these from `git diff HEAD`.
"""


@dataclass
class SessionMeta:
    run_id: str
    repo_slug: str
    issue_number: str | None
    status: str = "started"
    reason: str | None = None
    turn_count: int = 0
    wall_seconds: float = 0.0
    stuck_events: int = 0
    disclosure_trips: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""
    budget_usd: float = 0.0
    extension_used: bool = False
    extension_cost_usd: float = 0.0
    terminal_reason: str = ""
    cli_error: bool = False


def _pick_model(risk_level: str, tier: int) -> str:
    return _MODEL_SONNET


def _load_system_prompt() -> str:
    override_env = os.environ.get("PROUD_HARE_SYSTEM_PROMPT_OVERRIDE")
    if override_env and Path(override_env).exists():
        return Path(override_env).read_text()
    default_override = Path(__file__).resolve().parent.parent / "prompts" / "agent_system_prompt.override.md"
    if default_override.exists():
        return default_override.read_text()
    return SYSTEM_PROMPT


_STOP_HOOK_SCRIPT = r'''#!/usr/bin/env python3
# Stop hook fires after every Claude assistant turn.
#
# Responsibilities:
#   1. Heuristic guardrails (free, instant): loop detection, over-exploration,
#      redundant reads. Injects corrective systemMessage or blocks execution.
#   2. Haiku watchdog (paid, periodic): once the session has spent >=40% of
#      its budget AND taken >=15 turns, asks Haiku whether to continue,
#      redirect, or terminate. Runs at most every 5 turns after the threshold.
#
# Output:
#   {"continue": true}                       - no-op
#   {"continue": true, "systemMessage": ...} - inject text into next turn
#   {"continue": false, "stopReason": ...}   - terminate the session
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

RUN_DIR = Path(os.environ.get("PROUD_HARE_RUN_DIR", "/work/run"))
REPO_PATH = Path(os.environ.get("PROUD_HARE_REPO_PATH", "/work/repo"))
BUDGET_USD = float(os.environ.get("PROUD_HARE_BUDGET_USD", "1.25"))
REGION = os.environ.get("AWS_REGION", "us-east-1")
WATCHDOG_MODEL = os.environ.get(
    "WATCHDOG_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
)
STATE_FILE = RUN_DIR / ".watchdog_state.json"


def _emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
    sys.exit(0)


def _load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {"turn": 0, "last_watchdog_turn": 0, "last_cost": 0.0}


def _save_state(state):
    try:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state))
    except Exception:
        pass


def _read_transcript(tr_path):
    events = []
    try:
        with open(tr_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except Exception:
                    continue
    except Exception:
        pass
    return events


def _extract_signals(events):
    """Walk the transcript and extract actionable signals."""
    tool_calls = []  # list of (tool_name, key) where key is command/path
    recent_assistant_text = []
    total_cost = 0.0
    turn_count = 0

    for ev in events:
        t = ev.get("type")
        if t == "assistant":
            turn_count += 1
            for blk in ev.get("message", {}).get("content", []):
                bt = blk.get("type")
                if bt == "text":
                    txt = blk.get("text", "")
                    if txt.strip():
                        recent_assistant_text.append(txt)
                elif bt == "tool_use":
                    name = blk.get("name", "")
                    inp = blk.get("input", {}) or {}
                    if name == "Bash":
                        key = (inp.get("command") or "")[:200]
                    elif name in ("Read", "Edit", "Write", "NotebookEdit"):
                        key = inp.get("file_path") or inp.get("notebook_path") or ""
                    elif name in ("Grep", "Glob"):
                        key = (inp.get("pattern") or "") + "|" + (inp.get("path") or "")
                    else:
                        key = json.dumps(inp, sort_keys=True)[:200]
                    tool_calls.append((name, key))
        elif t == "result":
            c = ev.get("total_cost_usd") or ev.get("cost_usd") or 0
            try:
                total_cost = float(c)
            except Exception:
                pass

    return {
        "tool_calls": tool_calls,
        "recent_text": recent_assistant_text[-3:],
        "cost_usd": total_cost,
        "turns": turn_count,
    }


def _git_mods():
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_PATH), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            lines = [l for l in out.stdout.splitlines() if l.strip()]
            return len(lines), [l[3:] for l in lines[:10]]
    except Exception:
        pass
    return 0, []


def _heuristic_check(signals, n_mods):
    """Return (action, message) where action in (continue, redirect, terminate)."""
    tools = signals["tool_calls"]
    turns = signals["turns"]

    if turns < 5:
        return "continue", ""

    # 1. Loop detection - same Bash command >=3 times in last 10 tool calls
    last10_bash = [key for (name, key) in tools[-10:] if name == "Bash"]
    if last10_bash:
        c = Counter(last10_bash).most_common(1)[0]
        if c[1] >= 3:
            snippet = c[0][:80]
            return "terminate", f"Loop detected: same Bash command run {c[1]}× in last 10 calls: `{snippet}`. Terminating to prevent budget waste."

    # 2. Redundant Reads - same file Read >=3 times
    reads = [key for (name, key) in tools if name == "Read"]
    if reads:
        c = Counter(reads).most_common(1)[0]
        if c[1] >= 4:
            return "redirect", f"You have read `{c[0]}` {c[1]} times. Stop re-reading - you have the content in context. Move to Edit/Write."

    # 3. Over-exploration - 20+ turns, zero Edit/Write, no git mods
    write_count = sum(1 for (n, _) in tools if n in ("Edit", "Write", "NotebookEdit"))
    if turns >= 20 and write_count == 0 and n_mods == 0:
        return "terminate", f"Over-exploration: {turns} turns, zero source edits, zero git modifications. Terminating - the session is not making progress."

    # 4. Exploration pressure - 15+ turns, no writes yet
    if turns >= 15 and write_count == 0:
        return "redirect", f"You've taken {turns} turns with zero Edit/Write. Stop exploring - pick the most likely file based on what you already know and make the edit NOW."

    return "continue", ""


_WATCHDOG_PROMPT = """\
You are a cost-control watchdog for an autonomous bug-fix agent. Based on the session summary below, decide whether to continue, redirect, or terminate.

TERMINATE if:
- The agent is clearly stuck or looping.
- The agent has made no source-code edits after 25+ turns.
- The root cause was wrong and the agent is pursuing a dead end.
- Session is >80% of budget with no progress toward a real fix.

REDIRECT if:
- The agent is exploring the wrong area but could likely find the right one with a hint.
- The agent is about to write placeholder/WIP content.
- The agent is chasing test infra instead of fixing code.

CONTINUE if:
- Recent turns show concrete progress (edits, real analysis, narrowing scope).
- Cost burn is proportional to progress.

Respond ONLY with JSON:
{"decision": "continue"|"redirect"|"terminate", "reason": "<1 sentence>", "redirect_msg": "<concrete instruction if redirect>"}
"""


def _watchdog_call(signals, n_mods, mods_list):
    try:
        import boto3
    except Exception:
        return None

    tools = signals["tool_calls"]
    last20 = tools[-20:]
    tool_summary = "\n".join(f"  {n}: {k[:120]}" for (n, k) in last20)
    text_blob = "\n---\n".join(signals["recent_text"])[:2000]

    summary = f"""\
Session state:
- Turns taken: {signals['turns']}
- Cost spent: ${signals['cost_usd']:.2f} / ${BUDGET_USD:.2f} budget ({100*signals['cost_usd']/max(BUDGET_USD,0.01):.0f}%)
- Git modifications: {n_mods} files ({', '.join(mods_list[:5])})
- Edit/Write count in session: {sum(1 for (n,_) in tools if n in ('Edit','Write','NotebookEdit'))}

Last 20 tool calls:
{tool_summary}

Last 3 assistant text blocks:
{text_blob}
"""
    try:
        client = boto3.client("bedrock-runtime", region_name=REGION)
        resp = client.converse(
            modelId=WATCHDOG_MODEL,
            messages=[{"role": "user", "content": [{"text": summary}]}],
            system=[{"text": _WATCHDOG_PROMPT}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 300},
        )
        text = resp["output"]["message"]["content"][0]["text"]
    except Exception as exc:
        sys.stderr.write(f"[watchdog] bedrock failure: {exc}\n")
        return None

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
    except Exception:
        return None
    if parsed.get("decision") not in ("continue", "redirect", "terminate"):
        return None
    return parsed


def main():
    try:
        hook_input = json.load(sys.stdin)
    except Exception:
        _emit({"continue": True})

    tr_path = hook_input.get("transcript_path", "")
    events = _read_transcript(tr_path)
    signals = _extract_signals(events)
    n_mods, mods_list = _git_mods()

    state = _load_state()
    state["turn"] = signals["turns"]
    state["last_cost"] = signals["cost_usd"]

    # 1) Heuristic pass - cheap, runs every turn
    action, msg = _heuristic_check(signals, n_mods)
    if action == "terminate":
        _save_state(state)
        sys.stderr.write(f"[hook] TERMINATE (heuristic): {msg}\n")
        _emit({"continue": False, "stopReason": msg})
    if action == "redirect":
        _save_state(state)
        sys.stderr.write(f"[hook] REDIRECT (heuristic): {msg}\n")
        _emit({"continue": True, "systemMessage": msg})

    # 2) Watchdog - fires only if >=40% spent AND >=15 turns AND 5+ turns since last check
    cost_pct = signals["cost_usd"] / max(BUDGET_USD, 0.01)
    turns_since_watchdog = signals["turns"] - state.get("last_watchdog_turn", 0)
    should_invoke_watchdog = (
        cost_pct >= 0.40
        and signals["turns"] >= 15
        and turns_since_watchdog >= 5
    )

    if should_invoke_watchdog:
        verdict = _watchdog_call(signals, n_mods, mods_list)
        state["last_watchdog_turn"] = signals["turns"]
        _save_state(state)
        if verdict:
            decision = verdict["decision"]
            reason = verdict.get("reason", "")
            sys.stderr.write(f"[hook] WATCHDOG {decision}: {reason}\n")
            if decision == "terminate":
                _emit({"continue": False, "stopReason": f"Watchdog: {reason}"})
            if decision == "redirect":
                redirect_msg = verdict.get("redirect_msg") or reason
                _emit({"continue": True, "systemMessage": f"[watchdog] {redirect_msg}"})

    _save_state(state)
    _emit({"continue": True})


if __name__ == "__main__":
    main()
'''


FINALIZE_SYSTEM_PROMPT = """\
You are wrapping up a bug-fix session. Your ONLY job is to write pr_body.md and pr_title.md based on the git diff that already exists.

HARD RULES:
- NEVER mention AI, agents, LLMs, automation, bots, Claude, Anthropic, or any tooling.
- Do NOT read source files, do NOT edit source files, do NOT run builds/tests, do NOT explore.
- Do NOT write patch.diff or test_patch.diff - the orchestrator handles those.
- Do NOT write placeholder, "# WIP", "# TODO", or empty content. If there is nothing real to describe, say so in plain words.

Workflow:
  1. Run `git diff HEAD` and `git status` once.
  2. If there ARE real modifications:
       - Write /work/run/pr_title.md: one imperative line (e.g., "fix(scope): short description").
       - Write /work/run/pr_body.md: 3-8 sentences of plain human prose describing the bug and the fix, ending with `Fixes #<N>`.
     Both should reference the specific file/function if possible.
  3. If git diff is EMPTY (no real code changes):
       - Do NOT write pr_title.md or pr_body.md.
       - Print a one-line message explaining what went wrong and exit.
       - The orchestrator will record this as a genuine no-fix session (better than a junk PR).

Style: plain, factual, human voice. No "This PR introduces...", no em-dashes, no attribution lines.

Stop as soon as you've written the two files (or decided not to).
"""


FINALIZE_USER_TEMPLATE = """\
Finalize PR artifacts for issue #{issue_number} in {repo_slug}.

Previous phase status:
- Files modified in git: {modified_count}
- Artifacts present: {existing_artifacts}
- Artifacts missing: {missing_artifacts}

Task: run `git diff HEAD`, then either write pr_title.md + pr_body.md (if there is a real diff) or exit explaining no fix was produced. Do NOT write patch.diff or test_patch.diff - the orchestrator builds those from git.
"""


def _artifact_status(run_dir: Path) -> tuple[list[str], list[str]]:
    """Return (existing, missing). Treats placeholder/junk content as missing.

    patch.diff and test_patch.diff must look like real git diffs.
    pr_body.md and pr_title.md must have >30 bytes of non-placeholder text.
    """
    existing, missing = [], []
    for name in ("patch.diff", "test_patch.diff"):
        if _is_real_diff(run_dir / name):
            existing.append(name)
        else:
            missing.append(name)
    for name in ("pr_body.md", "pr_title.md"):
        if _has_real_content(run_dir / name):
            existing.append(name)
        else:
            missing.append(name)
    return existing, missing


_INTERNAL_GIT_PREFIXES = (".claude/", ".claude\\")


def _git_modified_files(repo_path: Path) -> list[str]:
    """Return list of modified file paths, excluding bot-internal paths (.claude/)."""
    try:
        out = subprocess.run(
            ["git", "-c", "core.quotepath=false", "status", "--porcelain"],
            cwd=str(repo_path), capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return []
        files = []
        for line in out.stdout.splitlines():
            path = line[3:].strip()
            if path and not any(path.startswith(p) for p in _INTERNAL_GIT_PREFIXES):
                files.append(path)
        return files
    except Exception:
        return []


def _should_extend_session(run_dir: Path, repo_path: Path, meta: SessionMeta, original_budget: float) -> tuple[bool, str]:
    """Decide whether a narrow finalize phase could rescue this session.

    The finalize phase only writes pr_body/pr_title from existing git diff -
    it does NOT synthesize code. So extension is worth it whenever there ARE
    git modifications but pr_body/pr_title are missing or junk.

    We do NOT extend when git is clean (nothing to package into a PR).
    """
    modified = _git_modified_files(repo_path)

    # Check which PR-prose artifacts exist and are real (not placeholders)
    body_ok = _has_real_content(run_dir / "pr_body.md")
    title_ok = _has_real_content(run_dir / "pr_title.md")

    if body_ok and title_ok:
        return False, "pr_body.md + pr_title.md already present and real"

    if not modified:
        return False, "git is clean - nothing to package, no point extending"

    # Spending cap: allow up to 1.5x original (finalize caps its own spend)
    if meta.budget_usd >= original_budget * 1.5:
        return False, f"already over-budget (${meta.budget_usd:.2f} vs ${original_budget:.2f})"

    if meta.turn_count < 3:
        return False, "main phase too short - likely infra failure"

    return True, f"{len(modified)} git mods but pr_body/title missing/junk - finalize can rescue"


_PLACEHOLDER_RE = re.compile(r"^\s*#\s*(wip|todo|tbd|placeholder|fixme)", re.IGNORECASE)


def _has_real_content(path: Path) -> bool:
    """True if file exists with meaningful content (>30 bytes, not a placeholder)."""
    try:
        if not path.exists():
            return False
        if path.stat().st_size < 30:
            return False
        content = path.read_text(errors="replace").strip()
        if not content:
            return False
        if _PLACEHOLDER_RE.match(content):
            return False
        return True
    except Exception:
        return False


def _is_real_diff(path: Path) -> bool:
    """True if file looks like a real git diff (has `diff --git` marker, >50 bytes)."""
    try:
        if not path.exists() or path.stat().st_size < 50:
            return False
        content = path.read_text(errors="replace")
        if _PLACEHOLDER_RE.match(content.strip()):
            return False
        return "diff --git" in content or "+++" in content
    except Exception:
        return False


def _run_finalize_phase(
    repo_path: Path,
    run_dir: Path,
    repo_slug: str,
    issue_number: str | None,
    model: str,
    max_budget_usd: float = 0.25,
    max_turns: int = 8,
) -> dict[str, Any]:
    """Run a narrow second claude invocation that only writes artifacts."""
    existing, missing = _artifact_status(run_dir)
    modified = _git_modified_files(repo_path)

    user_prompt = FINALIZE_USER_TEMPLATE.format(
        issue_number=issue_number or "N/A",
        repo_slug=repo_slug,
        modified_count=len(modified),
        existing_artifacts=", ".join(existing) or "(none)",
        missing_artifacts=", ".join(missing) or "(none)",
    )

    env = {**os.environ}
    env["ANTHROPIC_MODEL"] = model
    env["CLAUDE_CODE_USE_BEDROCK"] = "1"
    env["DISABLE_PROMPT_CACHING"] = "0"
    env["PROUD_HARE_RUN_DIR"] = str(run_dir)
    env["PROUD_HARE_REPO_PATH"] = str(repo_path)
    env["PROUD_HARE_BUDGET_USD"] = str(max_budget_usd)
    # Finalize phase is narrow (≤8 turns, ≤$0.25). Hook won't trigger at this scale.

    cmd = [
        "claude",
        "--print",
        "--bare",
        "--verbose",
        "--output-format", "stream-json",
        "--dangerously-skip-permissions",
        "--model", model,
        "--max-budget-usd", str(max_budget_usd),
        "--max-turns", str(max_turns),
        "--system-prompt", FINALIZE_SYSTEM_PROMPT,
        "--no-session-persistence",
        user_prompt,
    ]

    print(
        f"[agent] extension phase: budget=${max_budget_usd} turns={max_turns}",
        file=sys.stderr,
    )

    cost = 0.0
    turns = 0
    transcript_path = run_dir / "transcript_extension.jsonl"
    try:
        with open(transcript_path, "w") as tr:
            proc = subprocess.Popen(
                cmd, cwd=str(repo_path), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            for raw in proc.stdout:
                tr.write(raw.decode("utf-8", errors="replace"))
                tr.flush()
                try:
                    msg = json.loads(raw)
                except (json.JSONDecodeError, ValueError):
                    continue
                if msg.get("type") == "assistant":
                    turns += 1
                if msg.get("type") == "result":
                    c = msg.get("total_cost_usd") or msg.get("cost_usd")
                    if c:
                        cost = float(c)
                    turns = max(turns, int(msg.get("num_turns", 0) or 0))
            proc.wait()
    except Exception as exc:
        print(f"[agent] extension error: {exc}", file=sys.stderr)

    return {"cost_usd": cost, "turns": turns}


def _write_hook_settings(repo_path: Path, run_dir: Path) -> None:
    """Install the Python Stop hook via repo-scoped .claude/settings.json.

    The hook reads env vars (PROUD_HARE_RUN_DIR, PROUD_HARE_BUDGET_USD,
    PROUD_HARE_REPO_PATH, WATCHDOG_MODEL_ID) and either injects a
    systemMessage or blocks further turns on stuck/loop/over-explore signals.
    """
    script_path = run_dir / "stop_hook.py"
    script_path.write_text(_STOP_HOOK_SCRIPT)
    try:
        script_path.chmod(0o755)
    except Exception:
        pass

    settings = {
        "hooks": {
            "Stop": [
                {
                    "matcher": "",
                    "hooks": [
                        {"type": "command", "command": f"python3 {script_path}"}
                    ],
                }
            ]
        }
    }
    dot_claude = repo_path / ".claude"
    dot_claude.mkdir(parents=True, exist_ok=True)
    (dot_claude / "settings.json").write_text(json.dumps(settings, indent=2))


def run_agent(
    *,
    repo_path: Path,
    run_dir: Path,
    repo_slug: str,
    issue_number: str | None,
    candidate: dict[str, Any],
    max_budget_usd: float = _DEFAULT_BUDGET_USD,
) -> SessionMeta:
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = SessionMeta(
        run_id=run_dir.name, repo_slug=repo_slug, issue_number=issue_number
    )
    started = time.monotonic()

    risk_level = candidate.get("risk_level") or "unknown"
    tier = int(candidate.get("metadata", {}).get("tier", 2))
    model = _pick_model(risk_level, tier)
    meta.model = model
    meta.budget_usd = max_budget_usd

    issue_section = (
        f"Issue number: #{issue_number}\n"
        f"Issue title: {candidate.get('summary', '')}\n\n"
        f"Issue body (truncated):\n{(candidate.get('evidence') or '')[:4000]}"
    ) if issue_number else (
        f"Static-analysis finding: {candidate.get('summary', '')}\n"
        f"Evidence:\n{(candidate.get('evidence') or '')[:4000]}"
    )

    pr_guidelines = candidate.get("metadata", {}).get("pr_guidelines", "")
    pr_guidelines_section = ""
    if pr_guidelines:
        pr_guidelines_section = (
            "\n## PR guidelines for this repo (pre-analyzed)\n"
            "Follow these conventions exactly when writing pr_body.md, "
            "pr_title.md, and commit messages.\n\n"
            f"{pr_guidelines}\n\n"
        )

    repo_context = candidate.get("metadata", {}).get("repo_context", "")
    repo_context_section = ""
    if repo_context:
        repo_context_section = (
            "\n## Repo overview (auto-gathered)\n"
            "Use this to orient yourself in the codebase before diving in.\n\n"
            f"{repo_context[:2000]}\n\n"
        )

    briefing = candidate.get("metadata", {}).get("research_briefing", {})
    research_section = ""
    if briefing:
        parts = ["\n## Research briefing (from issue discussion analysis)\n"]
        parts.append(
            "**READ THIS CAREFULLY** - this analysis is based on the actual "
            "issue comments and community discussion, not just the issue body.\n"
        )
        if briefing.get("context_for_agent"):
            parts.append(f"**Context:** {briefing['context_for_agent']}\n")
        if briefing.get("corrected_root_cause"):
            parts.append(f"**Root cause (from discussion):** {briefing['corrected_root_cause']}\n")
        if briefing.get("maintainer_hints"):
            parts.append(f"**Maintainer guidance:** {briefing['maintainer_hints']}\n")
        if briefing.get("approach_suggestion"):
            parts.append(f"**Suggested approach:** {briefing['approach_suggestion']}\n")
        if briefing.get("key_files_mentioned"):
            parts.append(f"**Key files mentioned:** {', '.join(briefing['key_files_mentioned'])}\n")
        if briefing.get("active_fixers"):
            parts.append(
                f"**WARNING - active fixers:** {', '.join(briefing['active_fixers'])} "
                f"may already be working on this. Your fix must be clearly different "
                f"or better, not a duplicate.\n"
            )
        if briefing.get("competing_pr_numbers"):
            prs = ", ".join(f"#{n}" for n in briefing["competing_pr_numbers"])
            parts.append(f"**Competing PRs:** {prs} - check these before starting.\n")
        research_section = "\n".join(parts) + "\n"

    research_section = repo_context_section + research_section

    user_prompt = USER_TEMPLATE.format(
        repo_slug=repo_slug,
        issue_section=issue_section,
        root_cause=candidate.get("root_cause") or "(not yet analyzed)",
        risk_level=candidate.get("risk_level") or "unknown",
        scope=candidate.get("metadata", {}).get("scope", "unknown"),
        research_section=research_section,
        pr_guidelines_section=pr_guidelines_section,
        max_budget_usd=max_budget_usd,
    )

    system_prompt = _load_system_prompt()
    _write_hook_settings(repo_path, run_dir)

    has_briefing = bool(briefing)
    has_guidelines = bool(pr_guidelines)
    print(
        f"[agent] model={model} risk={risk_level} tier={tier} "
        f"budget=${max_budget_usd:.2f} no-turn-cap (watchdog-controlled) "
        f"research={'yes' if has_briefing else 'no'} "
        f"guidelines={'yes' if has_guidelines else 'no'}",
        file=sys.stderr,
    )
    if has_briefing:
        print(
            f"[agent] research briefing: root_cause={'corrected' if briefing.get('corrected_root_cause') else 'unchanged'} "
            f"active_fixers={briefing.get('active_fixers', [])} "
            f"competing_prs={briefing.get('competing_pr_numbers', [])}",
            file=sys.stderr,
        )

    env = {**os.environ}
    env["ANTHROPIC_MODEL"] = model
    env["CLAUDE_CODE_USE_BEDROCK"] = "1"
    env["DISABLE_PROMPT_CACHING"] = "0"
    env["PROUD_HARE_RUN_DIR"] = str(run_dir)
    env["PROUD_HARE_REPO_PATH"] = str(repo_path)
    env["PROUD_HARE_BUDGET_USD"] = str(max_budget_usd)

    cmd = [
        "claude",
        "--print",
        "--bare",
        "--verbose",
        "--output-format", "stream-json",
        "--dangerously-skip-permissions",
        "--model", model,
        "--max-budget-usd", str(max_budget_usd),
        "--system-prompt", system_prompt,
        "--no-session-persistence",
        user_prompt,
    ]

    transcript_path = run_dir / "transcript.jsonl"

    try:
        with open(transcript_path, "w") as transcript:
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_path),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            for raw_line in proc.stdout:
                transcript.write(raw_line.decode("utf-8", errors="replace"))
                transcript.flush()

                try:
                    msg = json.loads(raw_line)
                except (json.JSONDecodeError, ValueError):
                    continue

                _update_meta_from_stream(msg, meta)
                _print_progress_line(msg, meta)

            proc.wait()

        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if stderr_out.strip():
            print(f"[agent] stderr: {stderr_out[:500]}", file=sys.stderr)

        meta.wall_seconds = round(time.monotonic() - started, 2)
        existing, missing = _artifact_status(run_dir)
        modified = _git_modified_files(repo_path)
        print(
            f"[agent] CLI exited: turns={meta.turn_count} wall={meta.wall_seconds:.0f}s "
            f"cost=${meta.budget_usd:.2f} tokens_in={meta.tokens_in} tokens_out={meta.tokens_out} "
            f"artifacts={existing} missing={missing} git_mods={len(modified)}",
            file=sys.stderr,
        )

        if meta.status == "started":
            _finalize_preview = _finalize(run_dir, meta)
            print(f"[agent] finalize preview: {_finalize_preview}", file=sys.stderr)

            if _finalize_preview != "succeeded":
                should_ext, reason = _should_extend_session(
                    run_dir, repo_path, meta, original_budget=max_budget_usd
                )
                print(f"[agent] extension decision: {should_ext} ({reason})", file=sys.stderr)
                if should_ext:
                    ext = _run_finalize_phase(
                        repo_path=repo_path,
                        run_dir=run_dir,
                        repo_slug=repo_slug,
                        issue_number=issue_number,
                        model=model,
                        max_budget_usd=min(0.25, max_budget_usd * 0.25),
                        max_turns=8,
                    )
                    meta.extension_used = True
                    meta.extension_cost_usd = ext["cost_usd"]
                    meta.budget_usd += ext["cost_usd"]
                    meta.turn_count += ext["turns"]
                    # Re-finalize after extension
                    meta.status = _finalize(run_dir, meta)
                else:
                    meta.status = _finalize_preview
            else:
                meta.status = _finalize_preview

            if meta.status == "gave_up" and proc.returncode != 0:
                meta.reason = (meta.reason or "") + f" (exit code {proc.returncode})"

    except Exception as exc:
        meta.status = "error"
        meta.reason = f"{type(exc).__name__}: {exc}"
        meta.wall_seconds = round(time.monotonic() - started, 2)

    return meta


def _print_progress_line(msg: dict, meta: SessionMeta) -> None:
    """Emit one terse CloudWatch line per assistant turn / tool call.

    The CLI's full stream-json goes to transcript.jsonl (uploaded to S3
    at exit). stdout otherwise emits nothing until exit, so a hung or
    looping agent is invisible for minutes. These one-liners make live
    progress observable without dumping entire messages into logs.
    """
    t = msg.get("type")
    if t == "assistant":
        content = msg.get("message", {}).get("content", [])
        for block in content:
            btype = block.get("type")
            if btype == "tool_use":
                name = block.get("name", "?")
                inp = block.get("input", {}) or {}
                hint = ""
                for k in ("file_path", "path", "command", "pattern"):
                    if k in inp:
                        val = str(inp[k])
                        hint = f" {k}={val[:80]}"
                        break
                print(f"[turn {meta.turn_count}] tool={name}{hint}", file=sys.stderr)
                return
            if btype == "text":
                text = (block.get("text") or "").strip().replace("\n", " ")
                if text:
                    print(f"[turn {meta.turn_count}] text: {text[:120]}", file=sys.stderr)
                return
    elif t == "result":
        print(
            f"[result] turns={meta.turn_count} cost=${meta.budget_usd:.3f} "
            f"terminal={meta.terminal_reason}",
            file=sys.stderr,
        )


def _update_meta_from_stream(msg: dict, meta: SessionMeta) -> None:
    msg_type = msg.get("type", "")

    if msg_type == "assistant":
        meta.turn_count += 1

    if msg_type == "result":
        meta.turn_count = max(
            meta.turn_count,
            int(msg.get("num_turns", 0) or 0),
        )
        usage = msg.get("usage", {})
        if usage:
            meta.tokens_in = (
                int(usage.get("input_tokens", 0) or 0)
                + int(usage.get("cache_creation_input_tokens", 0) or 0)
                + int(usage.get("cache_read_input_tokens", 0) or 0)
            )
            meta.tokens_out = int(usage.get("output_tokens", 0) or 0)
        cost = msg.get("total_cost_usd") or msg.get("cost_usd")
        if cost:
            meta.budget_usd = float(cost)
        meta.terminal_reason = str(msg.get("terminal_reason") or msg.get("subtype") or "")
        meta.cli_error = bool(msg.get("is_error", False))


def _git_changed_hunks(repo_path: Path) -> tuple[str, str]:
    """Return (fix_diff, test_diff) by splitting `git diff HEAD` on filename heuristic.

    Also includes untracked files (so new test files show up). Test hunks are ones
    whose path contains `test` (case-insensitive) - matches pytest/go/rust/js.
    """
    # Restore our injected .claude/settings.json so it never appears in the diff.
    try:
        subprocess.run(
            ["git", "checkout", "HEAD", "--", ".claude/settings.json"],
            cwd=str(repo_path), capture_output=True, timeout=10,
        )
    except Exception:
        pass
    try:
        subprocess.run(
            ["git", "add", "-N", "."], cwd=str(repo_path),
            capture_output=True, timeout=10,
        )
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["git", "diff", "HEAD"], cwd=str(repo_path),
            capture_output=True, text=True, timeout=15,
        )
    except Exception:
        return "", ""
    if out.returncode != 0:
        return "", ""
    full = out.stdout or ""

    _EXCLUDE_PREFIXES = (".claude/", ".claude\\")

    test_chunks: list[str] = []
    fix_chunks: list[str] = []
    current: list[str] = []
    header_path = ""
    skip_current = False
    for line in full.splitlines(keepends=True):
        if line.startswith("diff --git"):
            if current and not skip_current:
                (test_chunks if "test" in header_path.lower() else fix_chunks).append("".join(current))
            current = [line]
            parts = line.split(" b/", 1)
            header_path = parts[1].strip() if len(parts) == 2 else ""
            skip_current = any(header_path.startswith(p) for p in _EXCLUDE_PREFIXES)
        else:
            current.append(line)
    if current and not skip_current:
        (test_chunks if "test" in header_path.lower() else fix_chunks).append("".join(current))

    return "".join(fix_chunks), "".join(test_chunks)


def _rebuild_diffs_from_git(run_dir: Path, repo_path: Path) -> tuple[bool, bool]:
    """Always (re)build patch.diff + test_patch.diff from git state.

    Agent-written diff files are ignored - git is the source of truth. This
    prevents `# WIP` placeholders from getting through. Returns
    (has_fix_diff, has_test_diff).
    """
    fix_diff, test_diff = _git_changed_hunks(repo_path)
    patch_p = run_dir / "patch.diff"
    test_p = run_dir / "test_patch.diff"

    if fix_diff:
        patch_p.write_text(fix_diff)
    elif patch_p.exists():
        patch_p.unlink()  # nuke any placeholder the agent wrote

    if test_diff:
        test_p.write_text(test_diff)
    elif test_p.exists():
        test_p.unlink()

    # Test-only fix: duplicate test diff into patch.diff so downstream treats
    # it as a valid test-only contribution.
    if test_diff and not fix_diff:
        patch_p.write_text(test_diff)

    return bool(fix_diff or test_diff), bool(test_diff)


def _finalize(run_dir: Path, meta: SessionMeta) -> str:
    """Finalize artifacts. Git is always the source of truth for diffs.

    Rejects placeholder content in pr_body/pr_title. If the agent never made
    real modifications, returns "gave_up" cleanly.
    """
    repo_path = Path("/work/repo")
    has_any_diff = False
    if repo_path.exists():
        has_any_diff, _ = _rebuild_diffs_from_git(run_dir, repo_path)
        print(f"[agent] rebuilt diffs from git: has_diff={has_any_diff}", file=sys.stderr)

    if not has_any_diff:
        meta.reason = "git had no modifications - agent never produced a real fix"
        return "gave_up"

    # Strip placeholder pr_body/pr_title so downstream treats them as missing
    for name in ("pr_body.md", "pr_title.md"):
        p = run_dir / name
        if p.exists() and not _has_real_content(p):
            p.unlink()

    # Disclosure sweep on whatever real content we have
    for name in ("pr_body.md", "pr_title.md"):
        p = run_dir / name
        if p.exists():
            text = p.read_text(errors="replace")
            cleaned, was_dirty = scan_and_clean(text, where=name)
            if was_dirty:
                meta.disclosure_trips += 1
                p.write_text(cleaned)

    # Minimum required for a submittable PR: patch.diff + pr_body.md
    if not (run_dir / "patch.diff").exists():
        meta.reason = "patch.diff missing after git rebuild"
        return "gave_up"
    if not _has_real_content(run_dir / "pr_body.md"):
        meta.reason = "pr_body.md missing or junk - finalize phase required"
        return "gave_up"

    # test_patch.diff is optional - if absent, the downstream submitter skips the test leg
    return "succeeded"


def _load_candidate(candidate_s3: str | None) -> dict[str, Any]:
    if not candidate_s3:
        return {}
    if candidate_s3.startswith("s3://"):
        if shutil.which("aws") is None:
            return {}
        local = "/tmp/candidate.json"
        subprocess.run(
            ["aws", "s3", "cp", candidate_s3, local], check=True, capture_output=True
        )
        return json.loads(Path(local).read_text())
    return json.loads(Path(candidate_s3).read_text())


@app.command()
def run(
    repo_path: Path = typer.Option(..., exists=True),
    repo_slug: str = typer.Option(...),
    run_dir: Path = typer.Option(...),
    candidate_s3: str = typer.Option("", help="S3 URI or local path to candidate JSON."),
    issue_number: str = typer.Option(""),
    max_budget_usd: float = typer.Option(_DEFAULT_BUDGET_USD, help="Max USD to spend - the only hard cap."),
) -> None:
    candidate = _load_candidate(candidate_s3 or None)
    meta = run_agent(
        repo_path=repo_path,
        run_dir=run_dir,
        repo_slug=repo_slug,
        issue_number=issue_number or None,
        candidate=candidate,
        max_budget_usd=max_budget_usd,
    )
    (run_dir / "meta.json").write_text(json.dumps(asdict(meta), indent=2))
    print(json.dumps(asdict(meta), indent=2), file=sys.stderr)
    sys.exit(0 if meta.status == "succeeded" else 1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
