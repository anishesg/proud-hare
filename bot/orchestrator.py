"""Scanner orchestrator - split into three Lambda handlers for Step Functions fan-out.

The workflow is:
  1. list_repos_handler    - loads repos.yaml, checks cooldowns, returns repo list (~2s)
  2. scan_repo_handler     - scans ONE repo: fetch issues, classify, triage, pick best (~60-90s)
  3. collect_handler       - collects per-repo winners, fetches guidelines, uploads to S3 (~10s)

Each repo gets its own Lambda invocation via Step Functions Map, so no single
invocation can timeout even with 15+ repos and many Bedrock calls.
"""
from __future__ import annotations

import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import boto3
    import yaml
except ImportError:
    boto3 = None  # type: ignore
    yaml = None  # type: ignore

from bot.classify import classify
from bot.discover import load_discovered
from bot.pr_guidelines import get_pr_guidelines
from bot.priority import priority_score
from bot.research import research_issue
from bot.scanners.issues import fetch_open_bug_issues, fetch_single_issue


def _fetch_single_issue(slug: str, issue_number: str | int, token: str):
    """Thin wrapper for readability in the target-issue fast path."""
    return fetch_single_issue(slug, issue_number, token=token)
from bot.selectivity import (
    gate_pre_fix, gate_pre_triage, issue_attempt_gate, repo_cooldown_gate, submit_delay_seconds,
)
from bot.state import State
from bot.triage import triage
from bot.turn_budget import compute_turn_budget
from bot.types import Candidate, CandidateKind, RepoConfig

_REGION = os.environ.get("AWS_REGION", "us-east-1")
_ARTIFACT_BUCKET = os.environ.get("ARTIFACT_BUCKET", "")
_GITHUB_SECRET_ARN = os.environ.get("GITHUB_SECRET_ARN", "")
_STATE_TABLE = os.environ.get("STATE_TABLE", "")
_REPOS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "repos.yaml"
_MAX_CANDIDATES_PER_RUN = 8


def _load_secret() -> dict[str, str]:
    if not _GITHUB_SECRET_ARN or boto3 is None:
        return {}
    sm = boto3.client("secretsmanager", region_name=_REGION)
    val = sm.get_secret_value(SecretId=_GITHUB_SECRET_ARN)
    return json.loads(val["SecretString"])


def _load_repos(state=None) -> list[dict]:
    static = []
    if yaml is not None:
        data = yaml.safe_load(_REPOS_CONFIG.read_text())
        static = [
            {
                "slug": r["slug"],
                "language": r.get("language", "unknown"),
                "test_cmd": r.get("test_cmd", "echo 'no test cmd'"),
                "contributing_url": r.get("contributing_url"),
                "install_cmd": r.get("install_cmd"),
                "tier": r.get("tier", 1),
                "notes": r.get("notes"),
                "requires_cla": r.get("requires_cla", False),
            }
            for r in data["repos"]
        ]

    discovered = []
    if state:
        try:
            discovered = load_discovered(state)
            print(f"[load_repos] {len(discovered)} discovered repos loaded")
        except Exception as exc:
            print(f"[load_repos] failed to load discovered repos: {exc}")

    static_slugs = {r["slug"] for r in static}
    merged = list(static)
    for d in discovered:
        if d.get("slug") not in static_slugs:
            merged.append(d)

    return merged


def _upload_candidate(s3_client: Any, candidate: Candidate, bucket: str, key: str) -> str:
    body = json.dumps(asdict(candidate), default=str)
    s3_client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json")
    return f"s3://{bucket}/{key}"


# ---------------------------------------------------------------------------
# Handler 1: List repos (fast - ~2s)
# ---------------------------------------------------------------------------

def _parse_repo_url(url: str) -> str | None:
    """Extract owner/repo from a GitHub URL. Returns None on malformed input."""
    s = url.strip().rstrip("/")
    for prefix in ("https://github.com/", "http://github.com/", "github.com/", "git@github.com:"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    if s.endswith(".git"):
        s = s[:-4]
    parts = s.split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return None
    return f"{parts[0]}/{parts[1]}"


def list_repos_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Return eligible repos (not on cooldown, kill switch off).

    Target mode: if event contains {target_repo_url, max_candidates?}, bypass
    repos.yaml + cooldown + CLA filters and run against that repo only.
    """
    if boto3 is None:
        return {"repos": [], "run_id": ""}

    state = State(table_name=_STATE_TABLE or None)
    if not state.bot_enabled():
        print("[list_repos] kill switch ON - aborting")
        return {"repos": [], "run_id": ""}

    secret = _load_secret()
    github_token = secret.get("github_token", os.environ.get("GITHUB_TOKEN", ""))
    if not github_token:
        print("[list_repos] no github_token - aborting")
        return {"repos": [], "run_id": ""}

    target_url = event.get("target_repo_url")
    if target_url:
        slug = _parse_repo_url(target_url)
        if not slug:
            print(f"[list_repos] malformed target_repo_url: {target_url}")
            return {"repos": [], "run_id": ""}
        max_candidates = int(event.get("max_candidates", 3))
        max_candidates = max(1, min(3, max_candidates))
        # Optional: pin to a specific issue number, bypassing the classifier +
        # triage + priority gates. Only the research kill-gate still fires.
        target_issue = event.get("target_issue_number")
        target_issue_str = str(target_issue) if target_issue else None
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-tgt-" + uuid.uuid4().hex[:4]
        tag = f"#{target_issue_str}" if target_issue_str else f"max={max_candidates}"
        print(f"[list_repos] run={run_id} TARGET mode slug={slug} {tag}")
        return {
            "repos": [{
                "slug": slug,
                "language": "unknown",
                "test_cmd": "echo 'no test cmd'",
                "contributing_url": None,
                "install_cmd": None,
                "tier": 1,
                "notes": "target-url run",
                "requires_cla": False,
                "_target_mode": True,
                "_max_candidates": max_candidates,
                "_target_issue": target_issue_str,
            }],
            "run_id": run_id,
            "mode": "target",
            "max_candidates": max_candidates,
        }

    all_repos = _load_repos(state)
    eligible = []
    for r in all_repos:
        if r.get("requires_cla"):
            print(f"[list_repos] skip {r['slug']}: requires CLA")
            continue
        g = repo_cooldown_gate(state, r["slug"])
        if not g.passed:
            print(f"[list_repos] skip {r['slug']}: {g.reason}")
            continue
        eligible.append(r)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    print(f"[list_repos] run={run_id} eligible={len(eligible)}/{len(all_repos)}")
    return {"repos": eligible, "run_id": run_id}


# ---------------------------------------------------------------------------
# Handler 2: Scan one repo (medium - ~60-90s)
# ---------------------------------------------------------------------------

def scan_repo_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Scan a single repo and return the best candidate (or null)."""
    if boto3 is None:
        return {"candidate": None}

    repo_data = event
    slug = repo_data.get("slug", "")
    tier = repo_data.get("tier", 1)
    language = repo_data.get("language", "unknown")

    if not slug:
        return {"candidate": None, "reason": "no slug"}

    state = State(table_name=_STATE_TABLE or None)
    secret = _load_secret()
    github_token = secret.get("github_token", os.environ.get("GITHUB_TOKEN", ""))

    repo_cfg = RepoConfig(
        slug=slug,
        language=language,
        test_cmd=repo_data.get("test_cmd", "echo 'no test cmd'"),
        contributing_url=repo_data.get("contributing_url"),
        install_cmd=repo_data.get("install_cmd"),
        tier=tier,
        notes=repo_data.get("notes"),
    )

    target_mode = bool(repo_data.get("_target_mode"))
    max_target_cands = int(repo_data.get("_max_candidates", 3))
    target_issue = repo_data.get("_target_issue")

    print(f"[scan] START {slug} tier={tier} lang={language}{' [TARGET]' if target_mode else ''}{f' pinned=#{target_issue}' if target_issue else ''}")

    # Short-circuit: if the daily / weekly PR budget is already exhausted,
    # don't burn Haiku calls classifying issues we can never act on.
    # Target-mode bypasses this (user explicitly asked for this repo).
    from bot.selectivity import daily_budget_gate
    if not target_mode:
        g = daily_budget_gate(state, slug)
        if not g.passed:
            print(f"[scan] BUDGET EXHAUSTED {slug}: {g.reason} - skipping scan")
            return {"candidates": [], "scores": [], "repo": slug, "language": language, "tier": tier}

    # Pinned-issue fast path: fetch just the specified issue, skip classifier +
    # triage + pre-fix gates. Research gate still runs in collect_handler.
    if target_issue:
        pinned = _fetch_single_issue(slug, target_issue, github_token)
        if not pinned:
            return {"candidate": None, "repo": slug, "reason": f"could not fetch #{target_issue}"}
        pinned = triage(pinned)  # still run triage to populate root_cause + risk
        # Force through even if triage wanted to drop - user explicitly targeted this.
        pinned.discard_reason = None
        pinned.confidence = max(pinned.confidence, 0.9)
        pinned.metadata["pinned"] = True  # Flag for budget boost in collect_handler
        print(f"[scan] PINNED WINNER {slug}#{target_issue}")
        return {
            "candidates": [asdict(pinned)],
            "scores": [10.0],  # Explicit pin = top priority
            "repo": slug, "language": language, "tier": tier,
        }

    try:
        raw: list[Candidate] = fetch_open_bug_issues(
            slug,
            limit_per_label=20 if target_mode else 8,
            token=github_token,
            include_unlabeled=target_mode,
        )
    except Exception as exc:
        print(f"[scan] FETCH FAIL {slug}: {exc}")
        return {"candidate": None, "repo": slug, "reason": str(exc)}

    print(f"[scan] {slug}: {len(raw)} raw issues fetched")

    scored: list[tuple[float, Candidate]] = []
    best: Candidate | None = None
    best_score: float = -1.0
    stats = {"classified": 0, "gate_pre_triage": 0, "triaged": 0, "gate_pre_fix": 0, "scored": 0}

    # Per-issue classify+triage is Haiku-bound and independent across issues,
    # so parallelize. State reads inside gate_pre_triage/gate_pre_fix hit
    # DynamoDB, which handles concurrency fine. Bedrock Converse is
    # thread-safe per-client (boto3 creates one HTTP session per thread).
    def _scan_one(c: Candidate) -> tuple[str, Candidate, float | None, str | None]:
        issue_tag = f"{slug}#{c.metadata.get('issue_number', '?')}"
        try:
            iss_num = c.metadata.get("issue_number", "")
            if iss_num:
                g = issue_attempt_gate(state, slug, iss_num)
                if not g.passed:
                    return issue_tag, c, None, f"ISSUE_ATTEMPTS: {g.reason}"
            c = classify(c)
            g = gate_pre_triage(
                state, c, token=github_token, bypass_rate_limits=target_mode
            )
            if not g.passed:
                return issue_tag, c, None, f"GATE_PRE_TRIAGE: {g.reason}"

            c = triage(c)
            if c.discard_reason:
                return issue_tag, c, None, f"TRIAGE: {c.discard_reason}"

            g = gate_pre_fix(state, c, bypass_rate_limits=target_mode)
            if not g.passed:
                return issue_tag, c, None, f"GATE_PRE_FIX: {g.reason}"

            score = priority_score(c, state, tier=tier)
            return issue_tag, c, score, None
        except Exception as exc:
            return issue_tag, c, None, f"ERROR: {type(exc).__name__}: {exc}"

    results: list[tuple[str, Candidate, float | None, str | None]] = []
    if raw:
        with ThreadPoolExecutor(max_workers=min(8, len(raw))) as exe:
            futures = [exe.submit(_scan_one, c) for c in raw]
            for fut in as_completed(futures):
                results.append(fut.result())

    # Stable reporting order by issue number so logs are readable.
    def _issue_sort_key(r):
        tag = r[0]
        num = tag.split("#")[-1]
        try:
            return int(num)
        except ValueError:
            return 10**9

    results.sort(key=_issue_sort_key)

    for issue_tag, c, score, drop_reason in results:
        stats["classified"] += 1
        print(
            f"[scan] CLASSIFY {issue_tag}: "
            f"conf={c.confidence:.2f} labels={c.metadata.get('labels', [])}"
        )
        if drop_reason is not None:
            # Telemetry: bucket drops by phase + repo so patterns show up
            # in DynamoDB. Keys look like "drop#TRIAGE#openclaw/openclaw".
            phase = drop_reason.split(":", 1)[0].strip()
            try:
                state.counter_inc(f"drop#{phase}#{slug}")
            except Exception:
                pass
            if drop_reason.startswith("GATE_PRE_TRIAGE"):
                print(f"[scan] GATE_PRE_TRIAGE DROP {issue_tag}: {drop_reason.split(': ',1)[1]}")
            elif drop_reason.startswith("TRIAGE"):
                stats["gate_pre_triage"] += 1
                print(f"[scan] TRIAGE DROP {issue_tag}: {drop_reason.split(': ',1)[1]}")
            elif drop_reason.startswith("GATE_PRE_FIX"):
                stats["gate_pre_triage"] += 1
                stats["triaged"] += 1
                print(f"[scan] GATE_PRE_FIX DROP {issue_tag}: {drop_reason.split(': ',1)[1]}")
            else:
                print(f"[scan] {drop_reason} on {issue_tag}")
            continue

        stats["gate_pre_triage"] += 1
        stats["triaged"] += 1
        stats["gate_pre_fix"] += 1
        stats["scored"] += 1
        print(
            f"[scan] TRIAGE OK {issue_tag}: "
            f"risk={c.risk_level} root_cause={c.root_cause!r:.100}"
        )
        print(f"[scan] SCORED {issue_tag}: score={score:.2f}")

        if target_mode:
            scored.append((score, c))
        elif score > best_score:
            best = c
            best_score = score

    print(
        f"[scan] {slug} PIPELINE: raw={len(raw)} → classify={stats['classified']} "
        f"→ pre_triage={stats['gate_pre_triage']} → triage={stats['triaged']} "
        f"→ pre_fix={stats['gate_pre_fix']} → scored={stats['scored']}"
    )

    if target_mode:
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:max_target_cands]
        if top:
            winner_list = [f"#{c.metadata.get('issue_number')} (score={s:.2f})" for s, c in top]
            print(f"[scan] {slug} TARGET WINNERS: {winner_list}")
            return {
                "candidates": [asdict(c) for _, c in top],
                "scores": [s for s, _ in top],
                "repo": slug,
                "tier": tier,
                "language": language,
            }
        print(f"[scan] {slug} TARGET: 0 survivors")
        return {"candidate": None, "repo": slug}

    if best:
        print(f"[scan] {slug} WINNER: #{best.metadata.get('issue_number')} score={best_score:.2f}")
        return {
            "candidate": asdict(best),
            "repo": slug,
            "tier": tier,
            "language": language,
            "score": best_score,
        }

    print(f"[scan] {slug}: 0 survivors")
    return {"candidate": None, "repo": slug}


# ---------------------------------------------------------------------------
# Handler 3: Collect winners, fetch guidelines, upload, build Fargate queue
# ---------------------------------------------------------------------------

def _reconstruct_candidate(cand_data: dict, repo: str) -> Candidate:
    """Reconstruct a Candidate from serialized scan output."""
    kind_val = cand_data.get("kind", "issue")
    try:
        kind = CandidateKind(kind_val)
    except ValueError:
        kind = CandidateKind.ISSUE
    return Candidate(
        repo=cand_data.get("repo", repo),
        kind=kind,
        summary=cand_data.get("summary", ""),
        evidence=cand_data.get("evidence", ""),
        file_path=cand_data.get("file_path"),
        line=cand_data.get("line"),
        metadata=cand_data.get("metadata", {}),
        confidence=float(cand_data.get("confidence", 0)),
        classifier_reason=cand_data.get("classifier_reason"),
        root_cause=cand_data.get("root_cause"),
        risk_level=cand_data.get("risk_level"),
    )


def collect_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Collect per-repo scan results, rank, fetch guidelines, output Fargate items."""
    if boto3 is None:
        return {"candidates": []}

    run_id = event.get("run_id", datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    scan_results = event.get("scan_results", [])

    state = State(table_name=_STATE_TABLE or None)
    secret = _load_secret()
    github_token = secret.get("github_token", os.environ.get("GITHUB_TOKEN", ""))
    s3 = boto3.client("s3", region_name=_REGION)
    bedrock = boto3.client("bedrock-runtime", region_name=_REGION)

    # --- Phase 1: Aggregate and rank all candidates from scan results ---
    scored: list[tuple[float, dict, str, str, int]] = []
    for result in scan_results:
        repo = result.get("repo", "")
        language = result.get("language", "unknown")
        tier = int(result.get("tier", 1))

        plural = result.get("candidates")
        if plural:
            scores = result.get("scores") or [0.0] * len(plural)
            for cand_data, score in zip(plural, scores):
                if cand_data:
                    scored.append((float(score), cand_data, repo, language, tier))
            continue

        cand_data = result.get("candidate")
        if not cand_data:
            continue
        score = float(result.get("score", 0))
        scored.append((score, cand_data, repo, language, tier))

    scored.sort(key=lambda x: x[0], reverse=True)
    print(f"[collect] run={run_id} total_scored={len(scored)} max_slots={_MAX_CANDIDATES_PER_RUN}")

    if not scored:
        print(f"[collect] run={run_id} - no candidates survived scan phase")
        return {"candidates": []}

    # --- Phase 2: Fetch PR guidelines (cached, cheap) ---
    guidelines_cache: dict[str, str] = {}
    repos_seen = {repo for _, _, repo, _, _ in scored[:_MAX_CANDIDATES_PER_RUN * 2]}
    for repo in repos_seen:
        if repo not in guidelines_cache:
            try:
                guidelines_cache[repo] = get_pr_guidelines(
                    repo, github_token, bedrock_client=bedrock, s3_client=s3,
                )
                print(f"[collect] guidelines OK for {repo}")
            except Exception as exc:
                print(f"[collect] guidelines FAIL for {repo}: {exc}")
                guidelines_cache[repo] = ""

    # --- Phase 3: Research (parallel) + queue, backfilling from pool on kills ---
    candidates_out: list[dict[str, Any]] = []
    research_kills = 0
    research_passes = 0

    # Run research calls for the pool concurrently (up to 8 threads), then process
    # in priority order so kills allow backfill from lower-ranked candidates.
    pool_slice = scored[:_MAX_CANDIDATES_PER_RUN * 3]  # look ahead 3× for backfill

    def _do_research(item: tuple) -> tuple:
        score, cand_data, repo, language, tier = item
        try:
            c = _reconstruct_candidate(cand_data, repo)
        except Exception as exc:
            return item, None, None, str(exc)
        c.metadata["pr_guidelines"] = guidelines_cache.get(repo, "")
        c.metadata["tier"] = tier
        try:
            briefing = research_issue(c, github_token, bedrock_client=bedrock)
        except Exception as exc:
            briefing = {}
            print(f"[collect] research ERROR {repo}#{c.metadata.get('issue_number','?')}: {exc}")
        return item, c, briefing, None

    research_results: list[tuple] = [None] * len(pool_slice)  # type: ignore
    with ThreadPoolExecutor(max_workers=8) as exe:
        futures = {exe.submit(_do_research, item): i for i, item in enumerate(pool_slice)}
        for fut in as_completed(futures):
            idx = futures[fut]
            research_results[idx] = fut.result()

    # Process in original priority order
    for res in research_results:
        if len(candidates_out) >= _MAX_CANDIDATES_PER_RUN:
            break
        if res is None:
            continue
        item, c, briefing, err = res
        score, cand_data, repo, language, tier = item

        if err or c is None:
            print(f"[collect] reconstruct FAIL {repo}: {err}")
            continue

        issue_num = str(c.metadata.get("issue_number", "unknown"))

        if briefing and briefing.get("kill"):
            reason = briefing.get("kill_reason", "research kill signal")
            research_kills += 1
            comments = briefing.get("_comment_count", 0)
            has_maintainer = briefing.get("_has_maintainer_comment", False)
            competing = briefing.get("_competing_pr_count", 0)
            print(
                f"[collect] RESEARCH KILL {repo}#{issue_num}: {reason} "
                f"(comments={comments} maintainer={has_maintainer} competing_prs={competing}) "
                f"- backfilling from pool ({len(pool_slice) - research_kills - research_passes} remaining)"
            )
            continue

        research_passes += 1
        if briefing:
            comments = briefing.get("_comment_count", 0)
            has_maintainer = briefing.get("_has_maintainer_comment", False)
            competing = briefing.get("_competing_pr_count", 0)
            c.metadata["research_briefing"] = briefing
            if briefing.get("corrected_root_cause"):
                c.root_cause = briefing["corrected_root_cause"]
            if briefing.get("risk_assessment"):
                c.risk_level = briefing["risk_assessment"]
            print(
                f"[collect] RESEARCH OK {repo}#{issue_num}: "
                f"comments={comments} maintainer={has_maintainer} competing_prs={competing} "
                f"active_fixers={briefing.get('active_fixers', [])} "
                f"root_cause={'corrected' if briefing.get('corrected_root_cause') else 'unchanged'}"
            )

        # --- Upload + queue ---
        repo_key = repo.replace("/", "__")
        candidate_key = f"candidates/{run_id}/{repo_key}/{issue_num}.json"
        result_prefix = f"s3://{_ARTIFACT_BUCKET}/runs/{run_id}/{repo_key}/{issue_num}/"

        candidate_s3 = _upload_candidate(s3, c, _ARTIFACT_BUCKET, candidate_key)

        budget = compute_turn_budget(
            repo_slug=repo,
            language=language,
            risk_level=c.risk_level or "medium",
        )
        # Pinned issues = user explicitly chose this target, so invest more:
        # 2x budget, 2x wall-clock. Large-codebase exploration dominates
        # token spend and the default $0.80 caps out around turn 80 in repos
        # like openclaw (thousands of TS files). Give the agent room to find
        # the right seam before it has to give up.
        if c.metadata.get("pinned"):
            from dataclasses import replace
            budget = replace(
                budget,
                max_turns=budget.max_turns * 2,
                max_wall_seconds=budget.max_wall_seconds * 2,
                max_budget_usd=round(budget.max_budget_usd * 2, 2),
            )

        candidates_out.append({
            "repo": repo,
            "issue_number": issue_num,
            "candidate_s3": candidate_s3,
            "result_s3_prefix": result_prefix,
            "submit_delay_seconds": submit_delay_seconds(),
            "max_turns": str(budget.max_turns),
            "max_wall_seconds": str(budget.max_wall_seconds),
            "max_budget_usd": str(budget.max_budget_usd),
            "priority_score": score,
        })
        print(
            f"[collect] QUEUED {repo}#{issue_num} "
            f"score={score:.2f} budget=${budget.max_budget_usd} "
            f"turns={budget.max_turns} risk={c.risk_level} "
            f"slot={len(candidates_out)}/{_MAX_CANDIDATES_PER_RUN}"
        )

    print(
        f"[collect] run={run_id} DONE: "
        f"queued={len(candidates_out)} killed={research_kills} "
        f"passed={research_passes} pool_size={len(scored)}"
    )
    return {"candidates": candidates_out}


# ---------------------------------------------------------------------------
# Legacy handler - kept for backwards compatibility during deploy transition
# ---------------------------------------------------------------------------

def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    return list_repos_handler(event, context)
