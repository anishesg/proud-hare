from __future__ import annotations

import os
from typing import Any

import httpx

from bot.types import Candidate, CandidateKind


def fetch_single_issue(
    repo_slug: str,
    issue_number: str | int,
    token: str | None = None,
) -> Candidate | None:
    """Fetch a single issue by number, bypassing label filters.

    Used by target-issue pinned mode. Returns None on fetch failure or if
    the issue is closed/not-found.
    """
    token = token or os.environ.get("GITHUB_TOKEN")
    if not token:
        return None

    owner, _, name = repo_slug.partition("/")
    if not name:
        return None

    query = """
    query($owner: String!, $name: String!, $num: Int!) {
      repository(owner: $owner, name: $name) {
        issue(number: $num) {
          number title body url state updatedAt
          comments(first: 1) { totalCount }
          labels(first: 20) { nodes { name } }
        }
      }
    }
    """
    try:
        resp = httpx.post(
            _GQL_ENDPOINT,
            json={"query": query, "variables": {
                "owner": owner, "name": name, "num": int(issue_number),
            }},
            headers={"Authorization": f"bearer {token}"},
            timeout=30,
        )
        resp.raise_for_status()
    except httpx.HTTPError:
        return None

    node = resp.json().get("data", {}).get("repository", {}).get("issue")
    if not node or node.get("state") != "OPEN":
        return None

    return Candidate(
        repo=repo_slug,
        kind=CandidateKind.ISSUE,
        summary=node["title"],
        evidence=(node.get("body") or "")[:4000],
        metadata={
            "issue_number": node["number"],
            "url": node["url"],
            "labels": [lbl["name"] for lbl in node["labels"]["nodes"]],
            "primary_label": "pinned",
            "updated_at": node.get("updatedAt"),
            "comment_count": node.get("comments", {}).get("totalCount", 0),
        },
    )

_GQL_ENDPOINT = "https://api.github.com/graphql"

# Priority order: what we pull first.  Maintainer-advertised > bug reports.
_PRIORITY_LABELS: list[list[str]] = [
    ["good first issue"],
    ["help wanted"],
    ["bug"],
    ["easy"],
    ["beginner"],
    ["low-hanging fruit"],
    ["type: bug"],
    ["kind/bug"],
]

_QUERY = """
query($owner: String!, $name: String!, $labels: [String!], $first: Int!) {
  repository(owner: $owner, name: $name) {
    issues(first: $first, states: OPEN, labels: $labels,
           orderBy: {field: UPDATED_AT, direction: DESC}) {
      nodes {
        number
        title
        body
        url
        updatedAt
        comments(first: 1) { totalCount }
        assignees(first: 1) { totalCount }
        labels(first: 20) { nodes { name } }
        timelineItems(itemTypes: [CROSS_REFERENCED_EVENT], first: 5) {
          nodes {
            ... on CrossReferencedEvent {
              source {
                ... on PullRequest { state }
              }
            }
          }
        }
      }
    }
  }
}
"""


def fetch_open_bug_issues(
    repo_slug: str,
    limit_per_label: int = 20,
    token: str | None = None,
    include_unlabeled: bool = False,
) -> list[Candidate]:
    """Fetch issues in priority order: good first issue > help wanted > bug.

    Only returns unassigned issues (assignees == 0). Dedupes by issue number
    across label queries so an issue with multiple labels appears once, tagged
    with the highest-priority label that matched.

    With include_unlabeled=True (target-URL mode), also runs an unfiltered
    query to catch [Bug]:-titled issues that were never label-tagged - repos
    that only partially label their bug reports would otherwise hide them
    from the scanner.
    """
    token = token or os.environ.get("GITHUB_TOKEN")
    if not token:
        return []

    owner, _, name = repo_slug.partition("/")
    if not name:
        return []

    seen: set[int] = set()
    out: list[Candidate] = []

    label_queries: list[list[str]] = list(_PRIORITY_LABELS)
    # Sentinel [] = "no label filter" - lets repos that don't label their bugs
    # still surface recent issues for the scanner's own confidence classifier
    # to sift through.
    if include_unlabeled:
        label_queries.append([])

    for labels in label_queries:
        variables: dict[str, Any] = {
            "owner": owner,
            "name": name,
            # GraphQL treats null-labels as "no filter" - send null, not [].
            "labels": labels if labels else None,
            "first": min(limit_per_label, 50),
        }
        try:
            resp = httpx.post(
                _GQL_ENDPOINT,
                json={"query": _QUERY, "variables": variables},
                headers={"Authorization": f"bearer {token}"},
                timeout=30,
            )
            resp.raise_for_status()
        except httpx.HTTPError:
            continue

        nodes = (
            resp.json()
            .get("data", {})
            .get("repository", {})
            .get("issues", {})
            .get("nodes", [])
            or []
        )
        for n in nodes:
            num = n.get("number")
            if num in seen:
                continue
            if n.get("assignees", {}).get("totalCount", 0) > 0:
                continue
            timeline = n.get("timelineItems", {}).get("nodes", []) or []
            open_prs = sum(
                1 for t in timeline
                if (t.get("source") or {}).get("state") == "OPEN"
            )
            if open_prs > 0:
                continue
            seen.add(num)
            all_labels = [lbl["name"] for lbl in n["labels"]["nodes"]]
            out.append(
                Candidate(
                    repo=repo_slug,
                    kind=CandidateKind.ISSUE,
                    summary=n["title"],
                    evidence=(n.get("body") or "")[:4000],
                    metadata={
                        "issue_number": num,
                        "url": n["url"],
                        "labels": all_labels,
                        "primary_label": labels[0] if labels else "unlabeled",
                        "updated_at": n.get("updatedAt"),
                        "comment_count": n.get("comments", {}).get("totalCount", 0),
                    },
                )
            )

    return out
