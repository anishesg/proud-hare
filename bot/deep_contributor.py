"""Deep contributor pipeline - sustained, high-quality contributions to key repos.

Separate from the broad scan pipeline. Maintains a pool of up to 3 "adopted"
repos where we've already landed merges. Each adopted repo gets:

  - A dedicated scan cycle (2x/day via EventBridge)
  - Thorough issue reading (not just classifier → triage; reads comments in depth)
  - 2-3 bug-fix PRs per cycle + 1 feature PR if feasible
  - Bug fixes use Sonnet; feature contributions use Opus
  - Follow-up enabled (reuses existing followup pipeline)

Lifecycle:
  1. Promotion: a repo enters the pool when it has ≥2 merged PRs AND belongs to
     a high-value org (Anthropic, OpenAI, Google, Meta, HuggingFace, Ollama).
  2. Health check: every cycle, evaluate each adopted repo's health score
     (merge rate, days since last merge, open PRs aging). Stale repos get
     a warning; two consecutive warnings → eviction.
  3. Eviction: repo is removed from the pool, slot opens for a new promotion.

DynamoDB schema:
  pk="DEEP_REPO"  sk=<repo_slug>  → adoption state, health, counters
  pk="DEEP_CYCLE" sk=<repo_slug>#<date> → per-cycle results
"""
from __future__ import annotations

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from typing import Any

try:
    import boto3
    import httpx
except ImportError:
    boto3 = None  # type: ignore
    httpx = None  # type: ignore

from bot.classify import classify
from bot.pr_guidelines import get_pr_guidelines
from bot.research import research_issue
from bot.scanners.issues import fetch_open_bug_issues
from bot.selectivity import daily_budget_gate, submit_delay_seconds
from bot.state import State
from bot.triage import triage
from bot.turn_budget import compute_turn_budget
from bot.types import Candidate, CandidateKind

_REGION = os.environ.get("AWS_REGION", "us-east-1")
_GITHUB_SECRET_ARN = os.environ.get("GITHUB_SECRET_ARN", "")
_STATE_TABLE = os.environ.get("STATE_TABLE", "")
_ARTIFACT_BUCKET = os.environ.get("ARTIFACT_BUCKET", "")
_AGENT_TASK_ARN = os.environ.get("AGENT_TASK_ARN", "")
_ECS_CLUSTER_ARN = os.environ.get("ECS_CLUSTER_ARN", "")
_ECS_SUBNET_IDS = os.environ.get("ECS_SUBNET_IDS", "").split(",") if os.environ.get("ECS_SUBNET_IDS") else []
_ECS_SECURITY_GROUP = os.environ.get("ECS_SECURITY_GROUP", "")

MAX_ADOPTED_REPOS = 3
MIN_MERGES_TO_ADOPT = 2
MAX_BUGS_PER_CYCLE = 3
MAX_FEATURES_PER_CYCLE = 1
STALE_DAYS_WARNING = 14
MAX_WARNINGS_BEFORE_EVICTION = 2

_MODEL_SONNET = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
_MODEL_OPUS = "us.anthropic.claude-opus-4-5-20251101-v1:0"

HIGH_VALUE_ORGS = {
    "anthropics", "openai", "google", "google-deepmind", "googleapis",
    "meta", "facebookresearch", "facebook",
    "huggingface", "ollama", "vercel", "pydantic",
    "vllm-project", "ray-project", "langchain-ai",
    "qdrant", "run-llama", "streamlit", "weaviate",
    "mistralai", "cohere-ai",
}

_FEATURE_LABELS = {
    "enhancement", "feature", "feature request", "feature-request",
    "rfc", "proposal", "improvement",
}

_BUG_LABELS = {
    "bug", "defect", "regression", "crash", "error",
    "good first issue", "help wanted", "up for grabs",
    "contributor-friendly",
}


# ---------------------------------------------------------------------------
# Repo understanding: discover actual labels, README, and structure
# ---------------------------------------------------------------------------

def _fetch_repo_labels(slug: str, token: str) -> tuple[set[str], set[str]]:
    """Fetch the repo's actual labels and classify into bug-like and feature-like.

    Returns (bug_labels, feature_labels) that are actual label names on the repo.
    This catches repos with custom labels like 'type: bug', 'kind/enhancement', etc.
    """
    bug_keywords = {"bug", "defect", "regression", "crash", "error", "fix", "broken"}
    feature_keywords = {"enhancement", "feature", "improvement", "rfc", "proposal", "request"}
    contrib_keywords = {"good first issue", "help wanted", "up for grabs", "contributor", "easy", "beginner"}

    bug_labels: set[str] = set()
    feature_labels: set[str] = set()
    page = 1
    while page <= 3:
        try:
            resp = httpx.get(
                f"https://api.github.com/repos/{slug}/labels",
                headers={"Authorization": f"token {token}", "Accept": "application/vnd.github+json"},
                params={"per_page": 100, "page": page},
                timeout=15,
            )
            if resp.status_code >= 300:
                break
            labels = resp.json()
            if not labels:
                break
            for lbl in labels:
                name = lbl.get("name", "")
                name_lower = name.lower()
                if any(kw in name_lower for kw in bug_keywords) or any(kw in name_lower for kw in contrib_keywords):
                    bug_labels.add(name)
                if any(kw in name_lower for kw in feature_keywords):
                    feature_labels.add(name)
            page += 1
        except Exception:
            break
    return bug_labels, feature_labels


def _fetch_discussed_issues(
    slug: str, token: str, min_comments: int = 3, limit: int = 20,
) -> list[dict]:
    """Fetch recently updated open issues with high discussion (community interest)."""
    try:
        resp = httpx.get(
            "https://api.github.com/search/issues",
            headers={"Authorization": f"token {token}", "Accept": "application/vnd.github+json"},
            params={
                "q": f"repo:{slug} is:issue is:open comments:>={min_comments} -label:wontfix -label:duplicate",
                "sort": "updated",
                "per_page": limit,
            },
            timeout=20,
        )
        if resp.status_code >= 300:
            return []
        return resp.json().get("items", [])
    except Exception:
        return []


def _fetch_approved_features(slug: str, token: str, limit: int = 10) -> list[dict]:
    """Find feature requests where a maintainer has shown interest."""
    try:
        resp = httpx.get(
            "https://api.github.com/search/issues",
            headers={"Authorization": f"token {token}", "Accept": "application/vnd.github+json"},
            params={
                "q": (
                    f"repo:{slug} is:issue is:open "
                    f"label:enhancement,\"feature request\",feature,improvement "
                    f"comments:>=1 -label:wontfix"
                ),
                "sort": "reactions-+1",
                "per_page": limit,
            },
            timeout=20,
        )
        if resp.status_code >= 300:
            return []
        return resp.json().get("items", [])
    except Exception:
        return []


def _fetch_repo_context(slug: str, token: str) -> str:
    """Build a brief repo context string from README + recent activity.

    This gets injected into the candidate metadata so the agent
    understands the project structure before diving into code.
    """
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    context_parts: list[str] = []

    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{slug}/readme",
            headers={**headers, "Accept": "application/vnd.github.raw+json"},
            timeout=15,
        )
        if resp.status_code < 300:
            readme = resp.text[:3000]
            context_parts.append(f"README (truncated):\n{readme}")
    except Exception:
        pass

    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{slug}",
            headers=headers,
            timeout=10,
        )
        if resp.status_code < 300:
            info = resp.json()
            context_parts.append(
                f"Repo: {info.get('full_name')} | "
                f"{info.get('language', 'unknown')} | "
                f"{info.get('stargazers_count', 0)} stars | "
                f"default branch: {info.get('default_branch', 'main')}"
            )
    except Exception:
        pass

    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{slug}/contents/",
            headers=headers,
            timeout=10,
        )
        if resp.status_code < 300:
            entries = resp.json()
            dirs = [e["name"] for e in entries if e["type"] == "dir"][:20]
            files = [e["name"] for e in entries if e["type"] == "file"][:10]
            context_parts.append(f"Top-level dirs: {', '.join(dirs)}")
            context_parts.append(f"Top-level files: {', '.join(files)}")
    except Exception:
        pass

    return "\n\n".join(context_parts)


@dataclass
class AdoptedRepo:
    slug: str
    org: str
    merged_count: int
    adopted_at: str
    last_merge_at: str
    warnings: int = 0
    bugs_opened_today: int = 0
    features_opened_today: int = 0
    health_score: float = 1.0


# ---------------------------------------------------------------------------
# Promotion logic: which repos are eligible to be adopted?
# ---------------------------------------------------------------------------

def _get_merge_counts(state: State) -> dict[str, int]:
    """Read success counters for all repos we've ever landed merges in."""
    counts: dict[str, int] = {}
    if state._table is None:
        for k, v in State._local_counters.items():
            if k.startswith("success#") and v > 0:
                counts[k.replace("success#", "")] = v
        return counts
    try:
        from boto3.dynamodb.conditions import Key as DDBKey, Attr
        resp = state._table.scan(
            FilterExpression=Attr("pk").eq("COUNTER") & Attr("sk").begins_with("success#"),
        )
        for item in resp.get("Items", []):
            repo = item["sk"].replace("success#", "")
            val = int(item.get("value", 0))
            if val >= MIN_MERGES_TO_ADOPT:
                counts[repo] = val
    except Exception:
        pass
    return counts


def _repo_org(slug: str) -> str:
    return slug.split("/")[0].lower()


def find_promotion_candidates(state: State) -> list[dict]:
    """Return repos eligible for adoption: ≥2 merges + high-value org."""
    merge_counts = _get_merge_counts(state)
    candidates = []
    for repo, count in merge_counts.items():
        org = _repo_org(repo)
        if org in HIGH_VALUE_ORGS and count >= MIN_MERGES_TO_ADOPT:
            candidates.append({"slug": repo, "org": org, "merged_count": count})
    candidates.sort(key=lambda x: x["merged_count"], reverse=True)
    return candidates


def get_adopted_repos(state: State) -> list[AdoptedRepo]:
    """Load currently adopted repos from DynamoDB."""
    if state._table is None:
        return []
    try:
        from boto3.dynamodb.conditions import Key as DDBKey
        resp = state._table.query(
            KeyConditionExpression=DDBKey("pk").eq("DEEP_REPO"),
        )
        repos = []
        for item in resp.get("Items", []):
            repos.append(AdoptedRepo(
                slug=item["sk"],
                org=item.get("org", ""),
                merged_count=int(item.get("merged_count", 0)),
                adopted_at=item.get("adopted_at", ""),
                last_merge_at=item.get("last_merge_at", ""),
                warnings=int(item.get("warnings", 0)),
                bugs_opened_today=int(item.get("bugs_opened_today", 0)),
                features_opened_today=int(item.get("features_opened_today", 0)),
                health_score=float(item.get("health_score", 1.0)),
            ))
        return repos
    except Exception:
        return []


def _save_adopted_repo(state: State, repo: AdoptedRepo) -> None:
    from decimal import Decimal
    state.put_item({
        "pk": "DEEP_REPO",
        "sk": repo.slug,
        "org": repo.org,
        "merged_count": repo.merged_count,
        "adopted_at": repo.adopted_at,
        "last_merge_at": repo.last_merge_at,
        "warnings": repo.warnings,
        "bugs_opened_today": repo.bugs_opened_today,
        "features_opened_today": repo.features_opened_today,
        "health_score": Decimal(str(repo.health_score)),
    })


def _remove_adopted_repo(state: State, slug: str) -> None:
    if state._table is None:
        return
    try:
        state._table.delete_item(Key={"pk": "DEEP_REPO", "sk": slug})
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Health check + eviction
# ---------------------------------------------------------------------------

def _compute_health(repo: AdoptedRepo, state: State) -> float:
    """Score 0.0–1.0. Factors: recent merges, open PR age, rejection rate."""
    score = 1.0

    if repo.last_merge_at:
        try:
            last = datetime.fromisoformat(repo.last_merge_at.replace("Z", "+00:00"))
            days_since = (datetime.now(timezone.utc) - last).days
            if days_since > STALE_DAYS_WARNING:
                score -= min(0.5, (days_since - STALE_DAYS_WARNING) * 0.05)
        except Exception:
            pass

    rate = state.repo_success_rate(repo.slug)
    if rate < 0.3:
        score -= 0.3

    failures = state.counter_get(f"failure#{repo.slug}")
    if failures >= 3:
        score -= 0.2

    return max(0.0, min(1.0, score))


def run_health_checks(state: State) -> list[dict]:
    """Check health of all adopted repos. Evict stale ones, promote new ones."""
    adopted = get_adopted_repos(state)
    evictions = []
    promotions = []

    for repo in adopted:
        repo.health_score = _compute_health(repo, state)

        today_str = date.today().isoformat()
        cycle_key = f"DEEP_CYCLE#{repo.slug}#{today_str}"
        existing_cycle = state.get_item("DEEP_CYCLE", f"{repo.slug}#{today_str}")
        if not existing_cycle:
            repo.bugs_opened_today = 0
            repo.features_opened_today = 0

        if repo.health_score < 0.4:
            repo.warnings += 1
            print(f"[deep] WARNING {repo.slug}: health={repo.health_score:.2f} warnings={repo.warnings}")
        else:
            repo.warnings = max(0, repo.warnings - 1)

        if repo.warnings >= MAX_WARNINGS_BEFORE_EVICTION:
            print(f"[deep] EVICTING {repo.slug}: {repo.warnings} consecutive warnings")
            _remove_adopted_repo(state, repo.slug)
            evictions.append({"slug": repo.slug, "reason": "stale", "health": repo.health_score})
        else:
            _save_adopted_repo(state, repo)

    current_count = len(adopted) - len(evictions)
    if current_count < MAX_ADOPTED_REPOS:
        candidates = find_promotion_candidates(state)
        current_slugs = {r.slug for r in adopted}
        for cand in candidates:
            if current_count >= MAX_ADOPTED_REPOS:
                break
            if cand["slug"] in current_slugs:
                continue
            now = datetime.now(timezone.utc).isoformat()
            new_repo = AdoptedRepo(
                slug=cand["slug"],
                org=cand["org"],
                merged_count=cand["merged_count"],
                adopted_at=now,
                last_merge_at=now,
            )
            _save_adopted_repo(state, new_repo)
            promotions.append(cand)
            current_count += 1
            print(f"[deep] PROMOTED {cand['slug']}: {cand['merged_count']} merges")

    return [
        *[{"action": "evict", **e} for e in evictions],
        *[{"action": "promote", **p} for p in promotions],
    ]


# ---------------------------------------------------------------------------
# Deep scan: thorough issue analysis for adopted repos
# ---------------------------------------------------------------------------

def _is_feature_issue(labels: list[str], title: str, extra_feature_labels: set[str] | None = None) -> bool:
    label_set = {l.lower() for l in labels}
    match_set = _FEATURE_LABELS | {l.lower() for l in (extra_feature_labels or set())}
    if label_set & match_set:
        return True
    title_lower = title.lower()
    return any(kw in title_lower for kw in ("add support", "feature request", "[feature]", "[enhancement]"))


def _is_bug_issue(labels: list[str], extra_bug_labels: set[str] | None = None) -> bool:
    label_set = {l.lower() for l in labels}
    match_set = _BUG_LABELS | {l.lower() for l in (extra_bug_labels or set())}
    return bool(label_set & match_set)


def _upload_candidate(s3_client, candidate: Candidate, bucket: str, key: str) -> str:
    body = json.dumps(asdict(candidate), default=str)
    s3_client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json")
    return f"s3://{bucket}/{key}"


def deep_scan_repo(
    state: State,
    repo: AdoptedRepo,
    token: str,
    bedrock,
    s3_client,
) -> list[dict]:
    """Deep-scan one adopted repo. Returns Fargate task items to launch."""
    slug = repo.slug

    g = daily_budget_gate(state, slug)
    if not g.passed:
        print(f"[deep] {slug} budget exhausted: {g.reason}")
        return []

    bugs_remaining = MAX_BUGS_PER_CYCLE - repo.bugs_opened_today
    features_remaining = MAX_FEATURES_PER_CYCLE - repo.features_opened_today

    if bugs_remaining <= 0 and features_remaining <= 0:
        print(f"[deep] {slug} cycle limits reached (bugs={repo.bugs_opened_today}, features={repo.features_opened_today})")
        return []

    # Phase 1: Understand the repo — discover actual labels and build context
    extra_bug_labels, extra_feature_labels = set(), set()
    try:
        extra_bug_labels, extra_feature_labels = _fetch_repo_labels(slug, token)
        if extra_bug_labels or extra_feature_labels:
            print(f"[deep] {slug} discovered labels: {len(extra_bug_labels)} bug-like, {len(extra_feature_labels)} feature-like")
    except Exception:
        pass

    repo_context = ""
    try:
        repo_context = _fetch_repo_context(slug, token)
    except Exception:
        pass

    # Phase 2: Multi-source issue discovery
    seen_numbers: set[int] = set()
    raw: list[Candidate] = []

    # Source A: Standard label-based fetch (higher limit for deep mode)
    try:
        label_issues = fetch_open_bug_issues(slug, limit_per_label=30, token=token, include_unlabeled=True)
        for c in label_issues:
            num = c.metadata.get("issue_number")
            if num and num not in seen_numbers:
                seen_numbers.add(num)
                raw.append(c)
    except Exception as exc:
        print(f"[deep] {slug} label fetch failed: {exc}")

    # Source B: Highly discussed issues (community interest signal)
    try:
        discussed = _fetch_discussed_issues(slug, token, min_comments=3, limit=15)
        for item in discussed:
            num = item.get("number")
            if num and num not in seen_numbers:
                seen_numbers.add(num)
                all_labels = [lbl["name"] for lbl in item.get("labels", [])]
                raw.append(Candidate(
                    repo=slug,
                    kind=CandidateKind.ISSUE,
                    summary=item.get("title", ""),
                    evidence=(item.get("body") or "")[:4000],
                    metadata={
                        "issue_number": num,
                        "url": item.get("html_url", ""),
                        "labels": all_labels,
                        "primary_label": "discussed",
                        "comment_count": item.get("comments", 0),
                    },
                ))
    except Exception as exc:
        print(f"[deep] {slug} discussed fetch failed: {exc}")

    # Source C: Approved/popular feature requests
    if features_remaining > 0:
        try:
            features = _fetch_approved_features(slug, token, limit=10)
            for item in features:
                num = item.get("number")
                if num and num not in seen_numbers:
                    seen_numbers.add(num)
                    all_labels = [lbl["name"] for lbl in item.get("labels", [])]
                    raw.append(Candidate(
                        repo=slug,
                        kind=CandidateKind.ISSUE,
                        summary=item.get("title", ""),
                        evidence=(item.get("body") or "")[:4000],
                        metadata={
                            "issue_number": num,
                            "url": item.get("html_url", ""),
                            "labels": all_labels,
                            "primary_label": "feature",
                            "comment_count": item.get("comments", 0),
                        },
                    ))
        except Exception as exc:
            print(f"[deep] {slug} feature fetch failed: {exc}")

    print(f"[deep] {slug}: {len(raw)} issues fetched (label + discussed + features)")

    # Phase 3: Evaluate and classify
    bug_candidates: list[tuple[float, Candidate]] = []
    feature_candidates: list[tuple[float, Candidate]] = []

    def _evaluate(c: Candidate) -> tuple[Candidate, float | None, str | None, bool]:
        """Returns (candidate, score, drop_reason, is_feature)."""
        labels = c.metadata.get("labels", [])
        title = c.summary or ""
        is_feature = _is_feature_issue(labels, title, extra_feature_labels)

        try:
            c = classify(c)
            if c.confidence < 0.50:
                return c, None, f"low confidence {c.confidence:.2f}", is_feature

            c = triage(c)
            if c.discard_reason:
                return c, None, f"triage discard: {c.discard_reason}", is_feature

            from bot.priority import priority_score
            score = priority_score(c, state, tier=1)
            return c, score, None, is_feature
        except Exception as exc:
            return c, None, f"error: {exc}", is_feature

    results = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(raw)))) as exe:
        futures = [exe.submit(_evaluate, c) for c in raw]
        for fut in as_completed(futures):
            results.append(fut.result())

    for c, score, drop_reason, is_feature in results:
        issue_tag = f"{slug}#{c.metadata.get('issue_number', '?')}"
        if drop_reason:
            print(f"[deep] DROP {issue_tag}: {drop_reason}")
            continue
        if is_feature:
            feature_candidates.append((score, c))
        else:
            bug_candidates.append((score, c))

    bug_candidates.sort(key=lambda x: x[0], reverse=True)
    feature_candidates.sort(key=lambda x: x[0], reverse=True)

    print(f"[deep] {slug}: {len(bug_candidates)} bugs, {len(feature_candidates)} features survived")

    # Research + queue
    tasks_out: list[dict] = []
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-deep-" + uuid.uuid4().hex[:4]

    guidelines = ""
    try:
        guidelines = get_pr_guidelines(slug, token, bedrock_client=bedrock, s3_client=s3_client)
    except Exception:
        pass

    def _research_and_queue(candidates, max_count, is_feature):
        queued = 0
        for score, c in candidates[:max_count * 2]:
            if queued >= max_count:
                break
            issue_num = str(c.metadata.get("issue_number", "unknown"))

            c.metadata["pr_guidelines"] = guidelines
            c.metadata["tier"] = 1
            c.metadata["deep_contributor"] = True
            if repo_context:
                c.metadata["repo_context"] = repo_context
            if is_feature:
                c.metadata["deep_feature"] = True

            try:
                briefing = research_issue(c, token, bedrock_client=bedrock)
            except Exception:
                briefing = {}

            if briefing and briefing.get("kill"):
                print(f"[deep] RESEARCH KILL {slug}#{issue_num}: {briefing.get('kill_reason')}")
                continue

            if briefing:
                c.metadata["research_briefing"] = briefing
                if briefing.get("corrected_root_cause"):
                    c.root_cause = briefing["corrected_root_cause"]

            model = _MODEL_OPUS if is_feature else _MODEL_SONNET
            budget = compute_turn_budget(
                repo_slug=slug,
                language="unknown",
                risk_level=c.risk_level or "medium",
            )
            if is_feature:
                from dataclasses import replace
                budget = replace(
                    budget,
                    max_turns=budget.max_turns * 2,
                    max_wall_seconds=budget.max_wall_seconds * 2,
                    max_budget_usd=round(budget.max_budget_usd * 3, 2),
                )

            repo_key = slug.replace("/", "__")
            candidate_key = f"candidates/{run_id}/{repo_key}/{issue_num}.json"
            candidate_s3 = _upload_candidate(s3_client, c, _ARTIFACT_BUCKET, candidate_key)
            result_prefix = f"s3://{_ARTIFACT_BUCKET}/runs/{run_id}/{repo_key}/{issue_num}/"

            tasks_out.append({
                "repo": slug,
                "issue_number": issue_num,
                "candidate_s3": candidate_s3,
                "result_s3_prefix": result_prefix,
                "submit_delay_seconds": submit_delay_seconds(),
                "max_turns": str(budget.max_turns),
                "max_wall_seconds": str(budget.max_wall_seconds),
                "max_budget_usd": str(budget.max_budget_usd),
                "model": model,
                "priority_score": score,
                "deep_contributor": True,
                "is_feature": is_feature,
            })
            queued += 1
            kind = "FEATURE" if is_feature else "BUG"
            print(f"[deep] QUEUED {kind} {slug}#{issue_num} model={'opus' if is_feature else 'sonnet'} budget=${budget.max_budget_usd}")

        return queued

    bugs_queued = _research_and_queue(bug_candidates, bugs_remaining, is_feature=False)
    features_queued = _research_and_queue(feature_candidates, features_remaining, is_feature=True)

    repo.bugs_opened_today += bugs_queued
    repo.features_opened_today += features_queued
    _save_adopted_repo(state, repo)

    today_str = date.today().isoformat()
    state.put_item({
        "pk": "DEEP_CYCLE",
        "sk": f"{slug}#{today_str}",
        "bugs_queued": bugs_queued,
        "features_queued": features_queued,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })

    return tasks_out


# ---------------------------------------------------------------------------
# Lambda handler
# ---------------------------------------------------------------------------

def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Deep contributor Lambda. Runs 2x/day via EventBridge.

    1. Health check + promote/evict
    2. Deep scan each adopted repo
    3. Return Fargate task items for Step Functions to launch
    """
    if boto3 is None:
        return {"candidates": [], "lifecycle": []}

    state = State(table_name=_STATE_TABLE or None)
    if not state.bot_enabled():
        return {"candidates": [], "lifecycle": [], "reason": "kill switch on"}

    secret_client = boto3.client("secretsmanager", region_name=_REGION)
    secret = json.loads(secret_client.get_secret_value(SecretId=_GITHUB_SECRET_ARN)["SecretString"])
    token = secret.get("github_token", "")
    bedrock = boto3.client("bedrock-runtime", region_name=_REGION)
    s3 = boto3.client("s3", region_name=_REGION)

    lifecycle = run_health_checks(state)
    print(f"[deep] health check: {len(lifecycle)} actions")

    adopted = get_adopted_repos(state)
    if not adopted:
        print("[deep] no adopted repos - waiting for promotions")
        return {"candidates": [], "lifecycle": lifecycle}

    all_tasks: list[dict] = []
    for repo in adopted:
        try:
            tasks = deep_scan_repo(state, repo, token, bedrock, s3)
            all_tasks.extend(tasks)
        except Exception as exc:
            print(f"[deep] scan error {repo.slug}: {exc}")

    print(f"[deep] DONE: {len(adopted)} repos scanned, {len(all_tasks)} tasks queued")
    return {"candidates": all_tasks, "lifecycle": lifecycle}
