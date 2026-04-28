"""Dynamic repo discovery - finds contributable repos from target orgs.

Runs as a Lambda on a daily schedule. For each target org:

  1. GraphQL enumerate repos (paginated).
  2. Hard-filter on activity, size, language, archive state.
  3. Crunch real contribution metrics per repo (merge velocity, external-PR
     acceptance rate, issue latency, backlog depth) - no LLM vibes.
  4. Score deterministically; rank; cache into DynamoDB for 24h.

Goal: surface repos that are recognizable (AI labs / big tech AI arms) AND
actually merge external PRs in a reasonable window. Dead repos, enterprise
tarpits, and repos with no external contributors get scored out.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

_REGION = os.environ.get("AWS_REGION", "us-east-1")
_STATE_TABLE = os.environ.get("STATE_TABLE", "")
_GITHUB_SECRET_ARN = os.environ.get("GITHUB_SECRET_ARN", "")


# ---------------------------------------------------------------------------
# Target orgs: AI labs + model providers + AI infra + big-tech AI arms
# ---------------------------------------------------------------------------
# Curated rather than exhaustive. Add here when a new lab publishes OSS.
TARGET_ORGS = [
    # ---- Frontier labs ----
    "anthropics",
    "openai",
    "google-deepmind",
    "google-gemini",
    "google",
    "googleapis",
    "meta-llama",
    "facebookresearch",
    "pytorch",
    "mistralai",
    "cohere-ai",
    "deepseek-ai",
    "QwenLM",
    "xai-org",
    "Stability-AI",
    # ---- AI infra / tooling ----
    "huggingface",
    "ollama",
    "vllm-project",
    "ggml-org",            # llama.cpp + ggml
    "modal-labs",
    "replicate",
    "togethercomputer",
    "ray-project",
    "run-llama",
    "langchain-ai",
    "langgraph-inc",
    "haystack-team",       # deepset-ai moved → verify
    "deepset-ai",
    "crewAIInc",
    "wandb",
    "mlflow",
    # ---- Vector DBs / search ----
    "qdrant",
    "weaviate",
    "chroma-core",
    "pinecone-io",
    "milvus-io",
    # ---- Devtools / AI-adjacent ----
    "vercel",
    "supabase",
    "prisma",
    "PostHog",
    "sentry",
    # ---- Big tech AI / research arms ----
    "microsoft",
    "Azure",
    "nvidia",
    "NVIDIA",
    "apple",
    "Netflix",
    "Shopify",
    "Cloudflare",
    "stripe",
    "github",
    # ---- Academic / research code ----
    "princeton-nlp",
    "stanford-crfm",
    "allenai",
    "eleutherai",
]

_LANGUAGES = {"Python", "TypeScript", "JavaScript", "Go", "Rust", "Java", "C++", "C", "Swift"}

# Goldilocks band. Below: hobby projects, inconsistent maintenance.
# Above: enterprise-maintained, strict review requirements, slow.
_STAR_MIN = 50
_STAR_MAX = 40000

# Activity floors.
_MAX_DAYS_SINCE_PUSH = 90         # dead repos skipped
_MAX_DAYS_SINCE_PUSH_SCORE = 14   # repos pushed within 2 wks score max activity

# Backlog thresholds. A repo that has 800 open PRs has maintainers drowning;
# a repo with 0 open PRs has no contributor culture.
_MIN_OPEN_PRS = 1
_MAX_OPEN_PRS = 300

# How many recent merged PRs to sample for velocity / external-acceptance.
_MERGE_SAMPLE = 30

# Score thresholds.
_MIN_SCORE_TO_KEEP = 55  # out of 100
_HARD_AVOID = {
    # From project memory: repos that auto-reject AI PRs.
    "torvalds/linux",
    "python/cpython",
    "curl/curl",
    "tldraw/tldraw",
    "matplotlib/matplotlib",
    "ghostty-org/ghostty",
}


# ---------------------------------------------------------------------------
# GraphQL
# ---------------------------------------------------------------------------

_GQL_ORG_REPOS = """
query($org: String!, $cursor: String) {
  organization(login: $org) {
    repositories(first: 50, after: $cursor, orderBy: {field: PUSHED_AT, direction: DESC}, privacy: PUBLIC) {
      pageInfo { hasNextPage endCursor }
      nodes {
        nameWithOwner
        primaryLanguage { name }
        stargazerCount
        isArchived
        isFork
        isTemplate
        pushedAt
        hasIssuesEnabled
        issues(states: OPEN, labels: ["bug", "good first issue", "help wanted"], first: 1) {
          totalCount
        }
        pullRequests(states: OPEN, first: 1) {
          totalCount
        }
        defaultBranchRef { name }
      }
    }
  }
}
"""


def _gh_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"bearer {token}",
        "Accept": "application/vnd.github+json",
    }


def _fetch_org_repos(org: str, token: str) -> list[dict]:
    """Enumerate public repos for an org, sorted by most recently pushed."""
    all_repos: list[dict] = []
    cursor = None
    for _ in range(4):  # up to 200 repos per org
        variables: dict[str, Any] = {"org": org}
        if cursor:
            variables["cursor"] = cursor

        try:
            resp = httpx.post(
                "https://api.github.com/graphql",
                json={"query": _GQL_ORG_REPOS, "variables": variables},
                headers=_gh_headers(token),
                timeout=30,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            print(f"[discover] {org} graphql error: {exc}")
            break

        body = resp.json()
        if body.get("errors"):
            # Most common: org doesn't exist (spelled wrong, renamed, or is
            # a user not an org). Don't retry.
            return []
        data = (
            body.get("data", {})
            .get("organization") or {}
        ).get("repositories", {})
        nodes = data.get("nodes") or []
        all_repos.extend(nodes)

        page = data.get("pageInfo", {})
        if not page.get("hasNextPage"):
            break
        cursor = page.get("endCursor")

    return all_repos


# ---------------------------------------------------------------------------
# Hard filters (cheap, before metrics fetch)
# ---------------------------------------------------------------------------

def _hard_filter(repo: dict) -> tuple[bool, str]:
    """Return (keep, reason_if_dropped)."""
    slug = repo.get("nameWithOwner", "")

    if slug in _HARD_AVOID:
        return False, "hard-avoid list"
    if repo.get("isArchived"):
        return False, "archived"
    if repo.get("isFork"):
        return False, "fork"
    if repo.get("isTemplate"):
        return False, "template"
    if not repo.get("hasIssuesEnabled", True):
        return False, "issues disabled"

    lang = (repo.get("primaryLanguage") or {}).get("name", "")
    if lang not in _LANGUAGES:
        return False, f"unsupported language: {lang or 'none'}"

    stars = repo.get("stargazerCount", 0) or 0
    if stars < _STAR_MIN:
        return False, f"too few stars ({stars} < {_STAR_MIN})"
    if stars > _STAR_MAX:
        return False, f"too many stars ({stars} > {_STAR_MAX})"

    pushed_at = repo.get("pushedAt")
    if pushed_at:
        try:
            pushed = datetime.fromisoformat(pushed_at.replace("Z", "+00:00"))
            days = (datetime.now(timezone.utc) - pushed).days
            if days > _MAX_DAYS_SINCE_PUSH:
                return False, f"stale ({days}d since push)"
        except ValueError:
            pass

    open_bugs = (repo.get("issues") or {}).get("totalCount", 0)
    if open_bugs < 1:
        return False, "no bug/gfi/help-wanted issues"

    open_prs = (repo.get("pullRequests") or {}).get("totalCount", 0)
    if open_prs > _MAX_OPEN_PRS:
        return False, f"PR backlog too deep ({open_prs} > {_MAX_OPEN_PRS})"
    if open_prs < _MIN_OPEN_PRS:
        return False, "zero open PRs (no contributor culture)"

    return True, ""


# ---------------------------------------------------------------------------
# Metrics (REST)
# ---------------------------------------------------------------------------

def _fetch_merged_prs(slug: str, token: str, limit: int = _MERGE_SAMPLE) -> list[dict]:
    """Most-recent merged PRs. GitHub's search API is the cheap way."""
    q = f"repo:{slug} is:pr is:merged"
    try:
        resp = httpx.get(
            "https://api.github.com/search/issues",
            params={"q": q, "sort": "updated", "order": "desc", "per_page": limit},
            headers=_gh_headers(token),
            timeout=20,
        )
        if resp.status_code >= 300:
            return []
        return resp.json().get("items", []) or []
    except httpx.HTTPError:
        return []


def _fetch_pr_detail(slug: str, pr_number: int, token: str) -> dict | None:
    """Pull created_at / merged_at / author_association. search/issues omits
    the last two, so one REST call per PR is needed."""
    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{slug}/pulls/{pr_number}",
            headers=_gh_headers(token),
            timeout=20,
        )
        if resp.status_code >= 300:
            return None
        return resp.json()
    except httpx.HTTPError:
        return None


def _fetch_recent_issues(slug: str, token: str, limit: int = 20) -> list[dict]:
    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{slug}/issues",
            params={"state": "all", "per_page": limit, "sort": "created", "direction": "desc"},
            headers=_gh_headers(token),
            timeout=20,
        )
        if resp.status_code >= 300:
            return []
        # Strip out PRs (issues endpoint mixes them).
        return [i for i in resp.json() or [] if "pull_request" not in i]
    except httpx.HTTPError:
        return []


def _has_workflows(slug: str, token: str) -> bool:
    """Cheap CI check. No CI = no way for us to verify fixes against the
    repo's own test suite beyond what the agent runs locally."""
    try:
        resp = httpx.get(
            f"https://api.github.com/repos/{slug}/contents/.github/workflows",
            headers=_gh_headers(token),
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            return isinstance(data, list) and len(data) > 0
    except httpx.HTTPError:
        pass
    return False


def _compute_metrics(slug: str, token: str) -> dict[str, Any]:
    """Per-repo metrics. All optional - missing fields default to neutral."""
    m: dict[str, Any] = {"slug": slug}

    merged = _fetch_merged_prs(slug, token, limit=_MERGE_SAMPLE)
    m["merged_sample_n"] = len(merged)

    if merged:
        # Pull details for the first 15 to keep the request count reasonable
        # (1 per PR = 15, plus enum = manageable).
        details: list[dict] = []
        with ThreadPoolExecutor(max_workers=5) as exe:
            futs = {exe.submit(_fetch_pr_detail, slug, pr["number"], token): pr for pr in merged[:15]}
            for fut in as_completed(futs):
                d = fut.result()
                if d:
                    details.append(d)

        ttms: list[float] = []
        external_merges = 0
        for d in details:
            created = d.get("created_at")
            merged_at = d.get("merged_at")
            if created and merged_at:
                try:
                    a = datetime.fromisoformat(created.replace("Z", "+00:00"))
                    b = datetime.fromisoformat(merged_at.replace("Z", "+00:00"))
                    ttms.append((b - a).total_seconds() / 3600.0)
                except ValueError:
                    pass
            assoc = d.get("author_association", "NONE")
            if assoc in ("NONE", "FIRST_TIME_CONTRIBUTOR", "CONTRIBUTOR"):
                external_merges += 1

        if ttms:
            m["median_ttm_hours"] = statistics.median(ttms)
            m["p25_ttm_hours"] = statistics.quantiles(ttms, n=4)[0] if len(ttms) >= 4 else min(ttms)
        if details:
            m["external_merge_rate"] = external_merges / len(details)

    # Issue response latency: for closed issues, median hours from created
    # to first maintainer comment. Skipped for simplicity; instead we use
    # total open issue count as a rough proxy (already in the GraphQL node).

    # Has CI
    m["has_ci"] = _has_workflows(slug, token)

    return m


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_repo(repo: dict, metrics: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Composite 0-100 score. Returns (score, breakdown)."""
    breakdown: dict[str, Any] = {}

    # 1. Recency of activity (0-20)
    pushed_at = repo.get("pushedAt")
    recency = 0
    if pushed_at:
        try:
            days = (
                datetime.now(timezone.utc)
                - datetime.fromisoformat(pushed_at.replace("Z", "+00:00"))
            ).days
            if days <= _MAX_DAYS_SINCE_PUSH_SCORE:
                recency = 20
            elif days <= 30:
                recency = 15
            elif days <= 60:
                recency = 8
            else:
                recency = 3
        except ValueError:
            pass
    breakdown["recency"] = recency

    # 2. Merge velocity (0-25). Lower median TTM = better.
    vel = 0
    ttm = metrics.get("median_ttm_hours")
    if ttm is not None:
        if ttm <= 24:
            vel = 25
        elif ttm <= 72:
            vel = 20
        elif ttm <= 24 * 7:
            vel = 15
        elif ttm <= 24 * 14:
            vel = 8
        else:
            vel = 3
    else:
        vel = 5  # no signal, give a nominal baseline
    breakdown["merge_velocity"] = vel
    breakdown["median_ttm_hours"] = ttm

    # 3. External acceptance (0-20). Repos that merge outside PRs score high.
    ext_rate = metrics.get("external_merge_rate", 0.0) or 0.0
    ext_score = min(20, int(ext_rate * 30))  # 67%+ external → full 20
    breakdown["external_rate"] = round(ext_rate, 2)
    breakdown["external_score"] = ext_score

    # 4. Goldilocks size (0-15)
    stars = repo.get("stargazerCount", 0) or 0
    if 200 <= stars <= 10000:
        size = 15
    elif 100 <= stars < 200 or 10000 < stars <= 25000:
        size = 10
    else:
        size = 5
    breakdown["size"] = size
    breakdown["stars"] = stars

    # 5. Has CI (0-10). Strong correlation with accepting PRs with tests.
    ci = 10 if metrics.get("has_ci") else 0
    breakdown["ci"] = ci

    # 6. Actionable-issue count (0-10). From GraphQL bug/gfi/help-wanted.
    open_bugs = (repo.get("issues") or {}).get("totalCount", 0)
    if open_bugs >= 10:
        issues_score = 10
    elif open_bugs >= 3:
        issues_score = 7
    elif open_bugs >= 1:
        issues_score = 4
    else:
        issues_score = 0
    breakdown["actionable_issues"] = issues_score
    breakdown["open_bugs"] = open_bugs

    total = recency + vel + ext_score + size + ci + issues_score
    return total, breakdown


# ---------------------------------------------------------------------------
# Config build
# ---------------------------------------------------------------------------

_LANG_DEFAULTS: dict[str, dict[str, Any]] = {
    "python":     {"install_cmd": "pip install -e '.[dev]'",          "test_cmd": "pytest -x -q"},
    "typescript": {"install_cmd": "npm install",                      "test_cmd": "npm test --silent"},
    "javascript": {"install_cmd": "npm install",                      "test_cmd": "npm test --silent"},
    "go":         {"install_cmd": "go mod download",                  "test_cmd": "go test ./..."},
    "rust":       {"install_cmd": "cargo build",                      "test_cmd": "cargo test"},
    "java":       {"install_cmd": "mvn install -DskipTests",          "test_cmd": "mvn test"},
    "c++":        {"install_cmd": "cmake -B build && cmake --build build", "test_cmd": "cd build && ctest"},
    "c":          {"install_cmd": "make",                             "test_cmd": "make test"},
    "swift":      {"install_cmd": "swift build",                      "test_cmd": "swift test"},
}


def _build_config(repo: dict, score: int, breakdown: dict[str, Any]) -> dict[str, Any]:
    slug = repo.get("nameWithOwner", "")
    stars = repo.get("stargazerCount", 0) or 0
    lang_raw = (repo.get("primaryLanguage") or {}).get("name", "unknown")
    lang = lang_raw.lower()
    defaults = _LANG_DEFAULTS.get(lang, {"install_cmd": None, "test_cmd": "echo 'no test cmd'"})

    # Tier: 1 = smaller/indie (higher merge probability), 2 = bigger.
    tier = 1 if stars < 3000 else 2

    return {
        "slug": slug,
        "language": lang,
        "tier": tier,
        "install_cmd": defaults["install_cmd"],
        "test_cmd": defaults["test_cmd"],
        "notes": (
            f"Discovered: {stars}⭐ score={score} "
            f"ttm={breakdown.get('median_ttm_hours')}h "
            f"ext={breakdown.get('external_rate')} "
            f"bugs={breakdown.get('open_bugs')}"
        ),
        "discovered": True,
        "discovery_score": score,
        "discovery_breakdown": breakdown,
        "default_branch": (repo.get("defaultBranchRef") or {}).get("name", "main"),
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def discover_repos(token: str, *, max_keep: int = 40) -> list[dict]:
    """Enumerate orgs → hard-filter → metrics → score → rank → top N."""
    all_repos: list[dict] = []
    drop_reasons: dict[str, int] = {}

    # Phase 1: org enumeration (orgs are independent; parallelize).
    with ThreadPoolExecutor(max_workers=8) as exe:
        futs = {exe.submit(_fetch_org_repos, org, token): org for org in TARGET_ORGS}
        for fut in as_completed(futs):
            org = futs[fut]
            try:
                repos = fut.result()
                print(f"[discover] {org}: {len(repos)} repos fetched")
                all_repos.extend(repos)
            except Exception as exc:
                print(f"[discover] {org} failed: {exc}")

    # Phase 2: hard filters.
    kept: list[dict] = []
    for r in all_repos:
        ok, reason = _hard_filter(r)
        if not ok:
            drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
            continue
        kept.append(r)
    print(
        f"[discover] hard-filter: {len(kept)}/{len(all_repos)} kept. "
        f"top drop reasons: "
        f"{sorted(drop_reasons.items(), key=lambda x: -x[1])[:5]}"
    )

    # Cap the metrics-fetch to the top N by stars to respect rate limits.
    # GitHub REST: 5000 req/hr; per repo we make ~3 calls + 15 PR details.
    # At 80 repos × 18 calls = 1440 requests - well within budget.
    kept.sort(key=lambda r: r.get("stargazerCount", 0), reverse=True)
    kept = kept[:80]

    # Phase 3: metrics fetch (parallel).
    metrics_by_slug: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=10) as exe:
        futs = {
            exe.submit(_compute_metrics, r["nameWithOwner"], token): r
            for r in kept
        }
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                metrics_by_slug[r["nameWithOwner"]] = fut.result()
            except Exception as exc:
                print(f"[discover] metrics {r['nameWithOwner']} failed: {exc}")

    # Phase 4: scoring.
    scored: list[tuple[int, dict, dict[str, Any]]] = []
    for r in kept:
        slug = r["nameWithOwner"]
        m = metrics_by_slug.get(slug, {})
        score, breakdown = _score_repo(r, m)
        scored.append((score, r, breakdown))

    scored.sort(key=lambda x: x[0], reverse=True)

    configs: list[dict] = []
    for score, r, breakdown in scored:
        if score < _MIN_SCORE_TO_KEEP:
            break
        configs.append(_build_config(r, score, breakdown))
        if len(configs) >= max_keep:
            break

    print(f"[discover] final: {len(configs)} repos score ≥ {_MIN_SCORE_TO_KEEP}")
    for c in configs[:10]:
        print(f"[discover]   {c['discovery_score']:3d}  {c['slug']:<45}  {c['notes']}")
    return configs


# ---------------------------------------------------------------------------
# State I/O
# ---------------------------------------------------------------------------

def _save_discovered(state, configs: list[dict]) -> None:
    ttl = int(time.time()) + 86400
    state.put_item({
        "pk": "DISCOVERED_REPOS",
        "sk": "latest",
        "repos": json.dumps(configs),
        "ttl": ttl,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })


def load_discovered(state) -> list[dict]:
    item = state.get_item("DISCOVERED_REPOS", "latest")
    if not item:
        return []
    repos_json = item.get("repos", "[]")
    if isinstance(repos_json, dict) and "S" in repos_json:
        repos_json = repos_json["S"]
    try:
        return json.loads(repos_json)
    except (json.JSONDecodeError, TypeError):
        return []


# ---------------------------------------------------------------------------
# Lambda entry
# ---------------------------------------------------------------------------

def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    try:
        import boto3
    except ImportError:
        return {"discovered": 0, "error": "boto3 not available"}

    from bot.state import State

    state = State(table_name=_STATE_TABLE or None)
    if not state.bot_enabled():
        return {"discovered": 0, "reason": "kill switch on"}

    sm = boto3.client("secretsmanager", region_name=_REGION)
    secret = json.loads(
        sm.get_secret_value(SecretId=_GITHUB_SECRET_ARN)["SecretString"]
    )
    token = secret.get("github_token", "")
    if not token:
        return {"discovered": 0, "error": "no github_token"}

    configs = discover_repos(token)
    _save_discovered(state, configs)
    return {"discovered": len(configs)}
