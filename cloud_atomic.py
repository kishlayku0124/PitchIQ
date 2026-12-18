"""PitchIQ V3: server-side guarded atomic cloud refresh client.

No network calls on import. Plan from one cloud baseline and pass that exact
baseline back for execution. Never replace it with a newer baseline on retry.
"""
from copy import deepcopy
import json
import os

import requests

import cloud_adapter
import cloud_store
import cloud_snapshot
import cloud_workflow
import cloud_writer


TABLES = tuple(cloud_store.TABLE_KEYS)
SEASON_START = 2026
WRITE_GATE_KEY = "atomic_write_authorization_v3:2026"
WRITE_ENV = "PITCHIQ_ENABLE_PRODUCTION_REFRESH"


class AtomicRefreshError(RuntimeError):
    """A refresh was refused, failed, or has an unverified outcome."""


def _validate_baseline(baseline):
    if not isinstance(baseline, dict) or set(baseline) != set(TABLES):
        raise AtomicRefreshError("Incomplete cloud baseline.")
    for table in TABLES:
        records = baseline[table]
        if not isinstance(records, list):
            raise AtomicRefreshError(f"Invalid baseline: {table}")
        seen = set()
        for row in records:
            if not isinstance(row, dict):
                raise AtomicRefreshError(f"Invalid baseline row: {table}")
            fields = cloud_store.TABLE_KEYS[table]
            if any(row.get(k) is None for k in fields):
                raise AtomicRefreshError(f"Missing baseline identity: {table}")
            identity = tuple(row[k] for k in fields)
            if identity in seen:
                raise AtomicRefreshError(f"Duplicate baseline identity: {table}")
            seen.add(identity)
            stamp = "published_at" if table == "published_snapshots" else "updated_at"
            if not row.get(stamp):
                raise AtomicRefreshError(f"Missing baseline timestamp: {table}")
    # Raw records must be losslessly JSON serializable; never normalize the baseline.
    json.dumps(baseline, allow_nan=False)


def read_cloud_state_v3():
    """Read all four tables using the existing verified pagination adapter."""
    baseline = {table: cloud_adapter._read_verified_records(table) for table in TABLES}
    _validate_baseline(baseline)
    return baseline


def production_gate_enabled_v3(baseline):
    _validate_baseline(baseline)
    return any(
        r["metadata_key"] == WRITE_GATE_KEY
        and isinstance(r.get("metadata_value"), dict)
        and set(r["metadata_value"]) == {"enabled"}
        and r["metadata_value"]["enabled"] is True
        for r in baseline["refresh_metadata"]
    )


def _prediction_updates_with_raw_originals(updates, baseline):
    """Match planner records semantically; use exact stored JSON for SQL CAS."""
    lookup = {
        (int(r["match_id"]), str(r["model_version"])): r["prediction_data"]
        for r in baseline["prediction_history"]
    }
    result = []
    seen = set()
    for update in updates:
        identity = (int(update["match_id"]), str(update["model_version"]))
        if identity in seen or identity not in lookup:
            raise AtomicRefreshError("Invalid or duplicate planned result update.")
        seen.add(identity)
        raw = lookup[identity]
        previous = update["original_prediction_data"]
        changes = update["changes"]
        if set(raw) != set(cloud_writer.PREDICTION_COLUMNS) or set(previous) != set(raw):
            raise AtomicRefreshError("Stored prediction schema mismatch.")
        for field in raw:
            if not cloud_writer.values_equal(raw[field], previous[field], field):
                raise AtomicRefreshError("Prediction baseline differs from planning input.")
        if not changes or not set(changes).issubset(cloud_writer.RESULT_FIELDS):
            raise AtomicRefreshError("Invalid result-only update.")
        merged = deepcopy(raw)
        merged.update(deepcopy(changes))
        planned = update["prediction_data"]
        if set(planned) != set(merged) or any(
            not cloud_writer.values_equal(merged[field], planned[field], field)
            for field in merged
        ):
            raise AtomicRefreshError("Result update differs from planned record.")
        result.append({
            "match_id": identity[0],
            "model_version": identity[1],
            "original_prediction_data": deepcopy(raw),
            "prediction_data": merged,
            "changes": deepcopy(changes),
        })
    return result


def prepare_guarded_request_v3(plan, baseline):
    """Build the RPC payload without network access or source mutations."""
    _validate_baseline(baseline)
    plan = deepcopy(plan)
    cloud_workflow.validate_cloud_refresh_plan_v3(plan)
    if plan["season_start"] != SEASON_START:
        raise AtomicRefreshError("Unsupported refresh season.")
    history = plan["history_plan"]
    predictions = plan["prediction_plan"]
    snapshot_plan = plan["snapshot_plan"]
    if history["existing_count"] != len(baseline["historical_matches"]):
        raise AtomicRefreshError("Historical baseline count differs from plan.")
    matches = [
        row for row in baseline["published_snapshots"]
        if int(row["season_start"]) == SEASON_START
    ]
    if len(matches) > 1:
        raise AtomicRefreshError("Duplicate season snapshots.")
    existing = matches[0] if matches else None
    if snapshot_plan["action"] == "unchanged":
        if existing is None:
            raise AtomicRefreshError("Unchanged snapshot missing from baseline.")
        snapshot = deepcopy(existing["snapshot_data"])
    else:
        snapshot = deepcopy(snapshot_plan["record"]["snapshot_data"])
    checked = cloud_snapshot.plan_snapshot_publish_v3(
        snapshot, existing_record=existing, season_start=SEASON_START
    )
    if checked["action"] != snapshot_plan["action"]:
        raise AtomicRefreshError("Snapshot baseline differs from plan.")
    updates = _prediction_updates_with_raw_originals(predictions["updates"], baseline)
    inserts = deepcopy(predictions["inserts"])
    stored_ids = {
        (int(row["match_id"]), str(row["model_version"]))
        for row in baseline["prediction_history"]
    }
    insert_ids = [(int(row["match_id"]), str(row["model_version"])) for row in inserts]
    if len(set(insert_ids)) != len(insert_ids) or set(insert_ids) & stored_ids:
        raise AtomicRefreshError("Prediction insert conflicts with baseline.")
    payload = {
        "p_expected": deepcopy(baseline),
        "p_history_inserts": deepcopy(history["inserts"]),
        "p_prediction_inserts": inserts,
        "p_prediction_updates": updates,
        "p_snapshot": snapshot,
    }
    # The raw baseline retains its exact original JSON; the plan is already JSON-safe.
    json.dumps(payload, allow_nan=False)
    return payload


def execute_guarded_refresh_v3(plan, baseline, *, dry_run=True, confirm_write=False):
    """Call the guarded RPC once. Default execution is a server-side rollback.

    Commit additionally requires the explicit flags, environment opt-in and
    database gate. Never retry automatically after an uncertain outcome.
    """
    if type(dry_run) is not bool or type(confirm_write) is not bool or dry_run == confirm_write:
        raise AtomicRefreshError("Invalid write confirmation flags.")
    if not dry_run:
        if os.getenv(WRITE_ENV) != "true":
            raise AtomicRefreshError("Python production refresh is disabled.")
        if not production_gate_enabled_v3(baseline):
            raise AtomicRefreshError("Database production write gate is disabled.")

    payload = prepare_guarded_request_v3(plan, baseline)
    payload.update(p_dry_run=dry_run, p_confirm_write=confirm_write)
    url, secret = cloud_store.get_cloud_config()
    try:
        response = requests.post(
            url + "/rest/v1/rpc/pitchiq_guarded_refresh_v3",
            headers={
                "apikey": secret,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=payload,
            timeout=120,
            allow_redirects=False,
        )
    except requests.RequestException:
        raise AtomicRefreshError(
            "Guarded refresh connection failed. Verify database state before retrying."
        ) from None
    if not 200 <= response.status_code < 300:
        raise AtomicRefreshError(
            f"Guarded RPC returned HTTP {response.status_code}. Verify database state before retrying."
        )
    try:
        report = response.json()
    except ValueError:
        raise AtomicRefreshError("Unverified RPC response. Verify database state before retrying.") from None

    if not isinstance(report, dict) or any(
        report.get(key) is not value
        for key, value in {
            "success": True,
            "dry_run": dry_run,
            "rolled_back": dry_run,
            "production_writes_enabled": not dry_run,
        }.items()
    ):
        raise AtomicRefreshError("Unexpected RPC execution status. Verify database state before retrying.")

    suffix = "_tested" if dry_run else ""
    expected = {
        "historical_inserts" + suffix: len(payload["p_history_inserts"]),
        "prediction_inserts" + suffix: len(payload["p_prediction_inserts"]),
        "prediction_updates" + suffix: len(payload["p_prediction_updates"]),
        "snapshot_action" + suffix: plan["snapshot_plan"]["action"],
        "prediction_count": payload["p_snapshot"]["prediction_count"],
    }
    for key, value in expected.items():
        if type(report.get(key)) is not type(value) or report[key] != value:
            raise AtomicRefreshError("RPC report differs from plan. Verify database state before retrying.")
    return deepcopy(report)
