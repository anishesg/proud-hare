from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

try:
    import boto3
    from boto3.dynamodb.conditions import Key as DDBKey, Attr
except ImportError:
    boto3 = None  # type: ignore
    DDBKey = None  # type: ignore
    Attr = None  # type: ignore


@dataclass
class PRRecord:
    repo: str
    issue_number: int | None
    patch_hash: str
    pr_url: str | None = None
    pr_number: int | None = None
    state: str = "draft"
    created_at: str | None = None
    last_checked: str | None = None
    review_comments: int = 0
    rejection_reason: str | None = None
    followup_count: int = 0


def patch_hash(patch: str) -> str:
    return hashlib.sha256(patch.encode()).hexdigest()[:16]


_COOLDOWN_TIERS = [3, 7, 14]  # days


class State:
    """DynamoDB-backed state: dedupe, kill switch, PR lifecycle, cooldowns.

    Locally (DYNAMODB_TABLE unset) this is an in-memory shim so the dry-run
    CLI works without AWS credentials.
    """

    def __init__(self, table_name: str | None = None):
        self.table_name = table_name or os.environ.get("DYNAMODB_TABLE")
        self._local: set[tuple[str, int | None, str]] = set()
        self._local_prs: dict[str, dict] = {}
        self._local_cooldowns: dict[str, float] = {}
        self._table = None
        if self.table_name and boto3 is not None:
            self._table = boto3.resource("dynamodb").Table(self.table_name)

    # --- kill switch ------------------------------------------------------

    def bot_enabled(self) -> bool:
        if self._table is None:
            return True
        resp = self._table.get_item(Key={"pk": "CONTROL", "sk": "bot_enabled"})
        return bool(resp.get("Item", {}).get("value", True))

    def disable_bot(self, reason: str) -> None:
        if self._table is None:
            return
        self._table.put_item(
            Item={"pk": "CONTROL", "sk": "bot_enabled", "value": False, "reason": reason}
        )

    # --- PR dedupe (backwards-compatible) ---------------------------------

    def already_submitted(self, record: PRRecord) -> bool:
        key = (record.repo, record.issue_number, record.patch_hash)
        if self._table is None:
            return key in self._local
        resp = self._table.get_item(
            Key={
                "pk": f"PR#{record.repo}",
                "sk": f"{record.issue_number}#{record.patch_hash}",
            }
        )
        return "Item" in resp

    def mark_submitted(self, record: PRRecord, pr_url: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        if self._table is None:
            self._local.add((record.repo, record.issue_number, record.patch_hash))
            self._local_prs[f"{record.repo}#{record.issue_number}"] = {
                "state": "draft", "pr_url": pr_url, "pr_number": record.pr_number,
            }
            return
        item = {
            "pk": f"PR#{record.repo}",
            "sk": f"{record.issue_number}#{record.patch_hash}",
            "pr_url": pr_url or "",
            "pr_number": record.pr_number or 0,
            "pr_state": record.state or "draft",
            "created_at": now,
            "last_checked": now,
            "review_comments": 0,
            "followup_count": 0,
            "gsi1pk": "PR_OPEN",
            "gsi1sk": f"{record.repo}#{record.issue_number}",
        }
        self._table.put_item(Item=item)

    # --- PR lifecycle -----------------------------------------------------

    def list_open_prs(self) -> list[dict]:
        if self._table is None:
            return [v for v in self._local_prs.values() if v.get("state") in ("draft", "open", "reviewed")]
        try:
            resp = self._table.query(
                IndexName="pr-state-gsi",
                KeyConditionExpression=DDBKey("gsi1pk").eq("PR_OPEN"),
            )
            return resp.get("Items", [])
        except Exception:
            return self._scan_open_prs_fallback()

    def _scan_open_prs_fallback(self) -> list[dict]:
        items = []
        params: dict = {
            "FilterExpression": Attr("pr_state").is_in(["draft", "open", "reviewed"]),
        }
        while True:
            resp = self._table.scan(**params)
            items.extend(resp.get("Items", []))
            if "LastEvaluatedKey" not in resp:
                break
            params["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
        return items

    def update_pr_state(self, repo: str, issue_number: int | None, patch_hash_val: str,
                        new_state: str, **kwargs) -> None:
        if self._table is None:
            k = f"{repo}#{issue_number}"
            if k in self._local_prs:
                self._local_prs[k]["state"] = new_state
            return
        now = datetime.now(timezone.utc).isoformat()
        update_parts = ["SET pr_state = :s, last_checked = :lc"]
        values: dict = {":s": new_state, ":lc": now}
        names: dict = {}
        if new_state in ("merged", "closed", "abandoned"):
            update_parts.append("REMOVE gsi1pk, gsi1sk")
        for k, v in kwargs.items():
            safe = f"#{k}"
            names[safe] = k
            values[f":{k}"] = v
            update_parts[0] += f", {safe} = :{k}"
        self._table.update_item(
            Key={"pk": f"PR#{repo}", "sk": f"{issue_number}#{patch_hash_val}"},
            UpdateExpression=" ".join(update_parts),
            ExpressionAttributeValues=values,
            **({"ExpressionAttributeNames": names} if names else {}),
        )

    def mark_merged(self, record: PRRecord) -> None:
        self.update_pr_state(record.repo, record.issue_number, record.patch_hash, "merged")
        self.counter_inc(f"success#{record.repo}")
        self.counter_inc(f"open_pr#{record.repo}", by=-1)

    def mark_closed(self, record: PRRecord, reason: str = "") -> None:
        self.update_pr_state(record.repo, record.issue_number, record.patch_hash,
                            "closed", rejection_reason=reason)
        self.counter_inc(f"failure#{record.repo}")
        self.counter_inc(f"open_pr#{record.repo}", by=-1)
        self.record_rejection(record.repo)

    def mark_abandoned(self, record: PRRecord, reason: str = "") -> None:
        self.update_pr_state(record.repo, record.issue_number, record.patch_hash,
                            "abandoned", rejection_reason=reason)
        self.counter_inc(f"open_pr#{record.repo}", by=-1)

    # --- PR lookup by number -----------------------------------------------

    def find_pr_by_number(self, repo: str, pr_number: int) -> dict | None:
        if self._table is None:
            for v in self._local_prs.values():
                if v.get("pr_number") == pr_number:
                    return v
            return None
        try:
            resp = self._table.query(
                KeyConditionExpression=DDBKey("pk").eq(f"PR#{repo}"),
                FilterExpression=Attr("pr_number").eq(pr_number),
            )
            items = resp.get("Items", [])
            return items[0] if items else None
        except Exception:
            return None

    # --- issue skip (assigned / closed externally) ------------------------

    def mark_issue_skip(self, repo: str, issue_number: int, reason: str) -> None:
        if self._table is None:
            return
        now = int(time.time())
        self._table.put_item(Item={
            "pk": "SKIP", "sk": f"{repo}#{issue_number}",
            "reason": reason,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "ttl": now + 30 * 86400,
        })

    def is_issue_skipped(self, repo: str, issue_number: int) -> bool:
        if self._table is None:
            return False
        resp = self._table.get_item(Key={"pk": "SKIP", "sk": f"{repo}#{issue_number}"})
        if "Item" not in resp:
            return False
        return int(resp["Item"].get("ttl", 0)) > int(time.time())

    # --- webhook delivery idempotency ------------------------------------

    def record_webhook_delivery(self, delivery_id: str) -> bool:
        """Returns True if this is a new delivery, False if already processed."""
        if self._table is None:
            return True
        try:
            self._table.put_item(
                Item={
                    "pk": "WEBHOOK", "sk": delivery_id,
                    "ttl": int(time.time()) + 86400,
                },
                ConditionExpression="attribute_not_exists(pk)",
            )
            return True
        except Exception:
            return False

    # --- repo cooldown ----------------------------------------------------

    def record_rejection(self, repo: str) -> None:
        count = self.counter_inc(f"rejection_30d#{repo}")
        tier = min(count - 1, len(_COOLDOWN_TIERS) - 1)
        days = _COOLDOWN_TIERS[tier]
        until = int(time.time()) + days * 86400
        if self._table is None:
            self._local_cooldowns[repo] = until
            return
        self._table.put_item(Item={
            "pk": "COOLDOWN", "sk": repo,
            "expires_at": until,
            "ttl": until,
        })

    def is_cooling_down(self, repo: str) -> bool:
        now = int(time.time())
        if self._table is None:
            return self._local_cooldowns.get(repo, 0) > now
        resp = self._table.get_item(Key={"pk": "COOLDOWN", "sk": repo})
        item = resp.get("Item")
        if not item:
            return False
        return int(item.get("expires_at", 0)) > now

    # --- success rate tracking --------------------------------------------

    def repo_success_rate(self, repo: str) -> float:
        successes = self.counter_get(f"success#{repo}")
        failures = self.counter_get(f"failure#{repo}")
        total = successes + failures
        if total == 0:
            return 0.5
        return successes / total

    # --- follow-up queue --------------------------------------------------

    def queue_followup(self, repo: str, pr_number: int, review_s3: str) -> None:
        if self._table is None:
            return
        self._table.put_item(Item={
            "pk": f"FOLLOWUP#{repo}",
            "sk": str(pr_number),
            "review_s3": review_s3,
            "created_at": datetime.now(timezone.utc).isoformat(),
        })

    def pop_followups(self, limit: int = 3) -> list[dict]:
        if self._table is None:
            return []
        items = []
        try:
            resp = self._table.scan(
                FilterExpression=Attr("pk").begins_with("FOLLOWUP#"),
                Limit=limit * 5,
            )
            items = resp.get("Items", [])[:limit]
        except Exception:
            return []
        for item in items:
            self._table.delete_item(Key={"pk": item["pk"], "sk": item["sk"]})
        return items

    # --- generic item access (for discovery cache etc.) -------------------

    def put_item(self, item: dict) -> None:
        if self._table is None:
            return
        self._table.put_item(Item=item)

    def get_item(self, pk: str, sk: str) -> dict | None:
        if self._table is None:
            return None
        resp = self._table.get_item(Key={"pk": pk, "sk": sk})
        return resp.get("Item")

    # --- simple counter helpers -------------------------------------------

    _local_counters: dict[str, int] = {}  # type: ignore[assignment]

    def counter_get(self, key: str) -> int:
        if self._table is None:
            return State._local_counters.get(key, 0)
        resp = self._table.get_item(Key={"pk": "COUNTER", "sk": key})
        return int(resp.get("Item", {}).get("value", 0))

    def counter_inc(self, key: str, by: int = 1) -> int:
        if self._table is None:
            State._local_counters[key] = State._local_counters.get(key, 0) + by
            return State._local_counters[key]
        resp = self._table.update_item(
            Key={"pk": "COUNTER", "sk": key},
            UpdateExpression="ADD #v :b",
            ExpressionAttributeNames={"#v": "value"},
            ExpressionAttributeValues={":b": by},
            ReturnValues="UPDATED_NEW",
        )
        return int(resp["Attributes"]["value"])
