
import json
import requests

from cloud_store import get_cloud_config, json_safe


class SnapshotExecutionError(RuntimeError):
    pass


def execute_snapshot_publish_v3(
    plan,
    *,
    dry_run=True,
    confirm_write=False
):
    """Execute a validated cloud snapshot publishing plan."""

    if not isinstance(plan, dict):
        raise TypeError("Snapshot plan must be a dictionary")

    if type(dry_run) is not bool:
        raise TypeError("dry_run must be boolean")

    if type(confirm_write) is not bool:
        raise TypeError("confirm_write must be boolean")

    action = plan.get("action")

    allowed_actions = {
        "insert",
        "replace",
        "unchanged"
    }

    if action not in allowed_actions:
        raise ValueError("Invalid snapshot action")

    if action == "unchanged":

        return {
            "success": True,
            "dry_run": dry_run,
            "action": "unchanged",
            "published": False
        }

    if plan.get("safe_to_publish") is not True:
        raise ValueError("Unsafe snapshot plan blocked")

    record = plan.get("record")

    if not isinstance(record, dict):
        raise ValueError("Snapshot record missing")

    required_record_fields = {
        "season_start",
        "model_version",
        "snapshot_data",
        "published_at"
    }

    if not required_record_fields.issubset(record):
        raise ValueError("Incomplete snapshot record")

    snapshot = record["snapshot_data"]

    if not isinstance(snapshot, dict):
        raise ValueError("Invalid snapshot payload")

    required_snapshot_fields = {
        "snapshot_version",
        "season_start",
        "model_version",
        "published_at_utc",
        "prediction_count",
        "dashboard"
    }

    if not required_snapshot_fields.issubset(snapshot):
        raise ValueError("Incomplete snapshot payload")

    if snapshot["season_start"] != record["season_start"]:
        raise ValueError("Snapshot season mismatch")

    if str(snapshot["model_version"]) != str(record["model_version"]):
        raise ValueError("Snapshot model mismatch")

    count = snapshot["prediction_count"]

    if type(count) is not int or count <= 0:
        raise ValueError("Empty or invalid snapshot")

    dashboard = snapshot["dashboard"]

    if not isinstance(dashboard, dict):
        raise ValueError("Invalid dashboard")

    rows = dashboard.get("data")

    if not isinstance(rows, list):
        raise ValueError("Invalid dashboard data")

    if len(rows) != count:
        raise ValueError("Prediction count mismatch")

    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Invalid dashboard row")

    identities = [
        row.get("MatchID")
        for row in rows
    ]

    if any(
        type(identity) is not int or identity <= 0
        for identity in identities
    ):
        raise ValueError("Invalid match identity")

    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate match identities")

    rpc_payload = json_safe({
        "p_snapshot": snapshot
    })

    json.dumps(
        rpc_payload,
        allow_nan=False
    )

    if dry_run:

        return {
            "success": True,
            "dry_run": True,
            "action": action,
            "published": False,
            "prediction_count": count,
            "season_start": record["season_start"]
        }

    if confirm_write is not True:
        raise PermissionError(
            "Explicit snapshot publishing confirmation required"
        )

    try:

        url, secret = get_cloud_config()

        endpoint = (
            url.rstrip("/")
            + "/rest/v1/rpc/pitchiq_publish_snapshot"
        )

        headers = {
            "apikey": secret,
            "Accept": "application/json",
            "Content-Type": "application/json"
        }

        # Legacy Supabase service-role JWT support.
        if secret.startswith("eyJ"):
            headers["Authorization"] = "Bearer " + secret

        response = requests.post(
            endpoint,
            headers=headers,
            json=rpc_payload,
            timeout=60
        )

    except Exception:

        raise SnapshotExecutionError(
            "Cloud snapshot request failed; "
            "verify cloud state before retrying"
        ) from None

    if not 200 <= response.status_code < 300:

        raise SnapshotExecutionError(
            f"Snapshot RPC rejected request "
            f"(HTTP {response.status_code})"
        )

    try:
        result = response.json()

    except Exception:

        raise SnapshotExecutionError(
            "Invalid snapshot RPC response; "
            "verify cloud state before retrying"
        ) from None

    if not isinstance(result, dict):
        raise SnapshotExecutionError(
            "Unexpected snapshot RPC response"
        )

    if result.get("success") is not True:
        raise SnapshotExecutionError(
            "Snapshot publication not confirmed"
        )

    returned_action = result.get("action")

    if returned_action not in allowed_actions:
        raise SnapshotExecutionError(
            "Unexpected snapshot RPC action"
        )

    return {
        "success": True,
        "dry_run": False,
        "action": returned_action,
        "planned_action": action,
        "published": returned_action in {
            "insert", "replace"
        },
        "prediction_count": count,
        "season_start": record["season_start"]
    }
