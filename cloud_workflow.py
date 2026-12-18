
"""
PitchIQ V3 unified cloud workflow.

Coordinates cloud storage planning and dry-run
execution without modifying production data.
"""

from datetime import datetime, timezone
from copy import deepcopy

import pandas as pd

import cloud_history
import cloud_history_executor
import cloud_writer
import cloud_reconcile
import cloud_transaction
import cloud_snapshot
import cloud_snapshot_executor


class CloudWorkflowError(RuntimeError):

    pass


def prepare_planned_authoritative_records_v3(existing_predictions, prediction_plan):
    """Project the exact post-transaction prediction records, in memory only."""
    cloud_writer.validate_schema(existing_predictions)

    records = {
        cloud_writer.prediction_identity(row): deepcopy(row)
        for row in existing_predictions.to_dict("records")
    }
    seen = set()

    for action in ("updates", "inserts"):
        entries = prediction_plan[action]
        if len(entries) != prediction_plan[
            "update_count" if action == "updates" else "insert_count"
        ]:
            raise CloudWorkflowError("Prediction plan count mismatch.")

        for entry in entries:
            data = entry["prediction_data"]
            identity = cloud_writer.prediction_identity(data)
            wrapper_identity = (entry["match_id"], entry["model_version"])

            if identity != wrapper_identity or identity in seen:
                raise CloudWorkflowError("Invalid or duplicate planned identity.")
            seen.add(identity)

            if set(data) != set(cloud_writer.PREDICTION_COLUMNS):
                raise CloudWorkflowError("Invalid planned prediction schema.")

            if action == "updates":
                if identity not in records:
                    raise CloudWorkflowError("Update has no stored prediction.")

                original = records[identity]
                changes = entry["changes"]
                if not set(changes).issubset(cloud_writer.RESULT_FIELDS):
                    raise CloudWorkflowError("Update changes protected fields.")

                # Keep the original prediction intact; apply result changes only.
                merged = deepcopy(original)
                merged.update(deepcopy(changes))
                for field in cloud_writer.PREDICTION_COLUMNS:
                    if not cloud_writer.values_equal(
                        merged[field], data[field], field
                    ):
                        raise CloudWorkflowError(
                            f"Planned update payload mismatch: {field}"
                        )
                records[identity] = merged
            else:
                if identity in records:
                    raise CloudWorkflowError("Insert would overwrite a prediction.")
                records[identity] = deepcopy(data)

    projected = pd.DataFrame(
        list(records.values()), columns=cloud_writer.PREDICTION_COLUMNS
    )
    cloud_writer.validate_schema(projected)
    return cloud_reconcile.prepare_authoritative_records_v3(projected)


def prepare_cloud_refresh_v3(
    history,
    existing_history_records,
    existing_predictions,
    incoming_predictions,
    snapshot_payload,
    existing_snapshot_record=None,
    season_start=2026,
    now=None
):

    if now is None:

        now = datetime.now(timezone.utc)

    # Historical synchronization

    history_plan = cloud_history.plan_history_sync_v3(
        history.copy(deep=True),
        deepcopy(existing_history_records)
    )

    if history_plan["conflict_count"] != 0:

        raise CloudWorkflowError(
            "Historical record conflicts detected."
        )

    if history_plan["cloud_only_count"] != 0:

        raise CloudWorkflowError(
            "Candidate history is missing cloud records."
        )

    if not history_plan["safe_to_insert"]:

        raise CloudWorkflowError(
            "Historical insertion plan is unsafe."
        )

    # Prediction synchronization

    prediction_plan = cloud_writer.plan_prediction_writes_v3(
        existing_predictions.copy(deep=True),
        incoming_predictions.copy(deep=True),
        now=now
    )

    # Reconcile against the exact records that will exist after prediction writes.
    authoritative = prepare_planned_authoritative_records_v3(
        existing_predictions,
        prediction_plan
    )
    reconciliation = cloud_reconcile.reconcile_snapshot_v3(
        deepcopy(snapshot_payload),
        authoritative,
        now=now
    )

    # Only the reconciled payload may enter the snapshot publication planner.
    snapshot_plan = cloud_snapshot.plan_snapshot_publish_v3(
        reconciliation["payload"],
        existing_record=deepcopy(
            existing_snapshot_record
        ),
        season_start=season_start,
        now=now
    )

    snapshot_action = snapshot_plan["action"]

    if snapshot_action != "unchanged":

        if not snapshot_plan["safe_to_publish"]:

            raise CloudWorkflowError(
                "Snapshot publication plan is unsafe."
            )

    return {

        "season_start": int(season_start),

        "prepared_at_utc": now.isoformat(),

        "history_plan": history_plan,

        "prediction_plan": prediction_plan,

        "snapshot_plan": snapshot_plan,

        "summary": {

            "historical_inserts":
                history_plan["insert_count"],

            "historical_conflicts":
                history_plan["conflict_count"],

            "prediction_inserts":
                prediction_plan["insert_count"],

            "prediction_updates":
                prediction_plan["update_count"],

            "snapshot_action":
                snapshot_action,

            "snapshot_matched_predictions":
                reconciliation["matched_predictions"],

            "snapshot_reconciled_values":
                reconciliation["reconciled_values"]

        }

    }


def validate_cloud_refresh_plan_v3(plan):

    required = {

        "season_start",
        "prepared_at_utc",
        "history_plan",
        "prediction_plan",
        "snapshot_plan",
        "summary"

    }

    if not isinstance(plan, dict):

        raise CloudWorkflowError(
            "Refresh plan must be a dictionary."
        )

    if not required.issubset(plan):

        raise CloudWorkflowError(
            "Refresh plan is incomplete."
        )

    history_plan = plan["history_plan"]

    prediction_plan = plan["prediction_plan"]

    snapshot_plan = plan["snapshot_plan"]

    if not history_plan["safe_to_insert"]:

        raise CloudWorkflowError(
            "Unsafe historical plan."
        )

    if history_plan["conflict_count"] != 0:

        raise CloudWorkflowError(
            "Historical conflicts detected."
        )

    if history_plan["cloud_only_count"] != 0:

        raise CloudWorkflowError(
            "Candidate history is incomplete."
        )

    if len(history_plan["inserts"]) != (
        history_plan["insert_count"]
    ):

        raise CloudWorkflowError(
            "Historical insert count mismatch."
        )

    if len(prediction_plan["inserts"]) != (
        prediction_plan["insert_count"]
    ):

        raise CloudWorkflowError(
            "Prediction insert count mismatch."
        )

    if len(prediction_plan["updates"]) != (
        prediction_plan["update_count"]
    ):

        raise CloudWorkflowError(
            "Prediction update count mismatch."
        )

    if snapshot_plan["action"] != "unchanged":

        if not snapshot_plan["safe_to_publish"]:

            raise CloudWorkflowError(
                "Unsafe snapshot plan."
            )

    return True


def execute_cloud_refresh_v3(
    plan,
    *,
    dry_run=True,
    confirm_write=False
):

    # Production execution intentionally disabled
    # until end-to-end validation is completed.

    if dry_run is not True:

        raise CloudWorkflowError(
            "Production cloud refresh is disabled."
        )

    if confirm_write is not False:

        raise CloudWorkflowError(
            "Write confirmation is disabled at this stage."
        )

    plan = deepcopy(plan)

    validate_cloud_refresh_plan_v3(plan)

    reports = {}

    # Stage 1: Historical inserts

    reports["history"] = (
        cloud_history_executor.execute_history_inserts_v3(
            plan["history_plan"]["inserts"],
            dry_run=True,
            confirm_write=False
        )
    )

    if reports["history"].get("success") is not True:

        raise CloudWorkflowError(
            "Historical dry-run failed."
        )

    if reports["history"].get("dry_run") is not True:

        raise CloudWorkflowError(
            "Historical dry-run protection failed."
        )

    # Stage 2: Prediction inserts and result updates

    reports["predictions"] = (
        cloud_transaction.execute_prediction_transaction_v3(
            plan["prediction_plan"],
            confirm_write=False
        )
    )

    if reports["predictions"].get("success") is not True:

        raise CloudWorkflowError(
            "Prediction dry-run failed."
        )

    if reports["predictions"].get("dry_run") is not True:

        raise CloudWorkflowError(
            "Prediction dry-run protection failed."
        )

    # Stage 3: Public snapshot

    reports["snapshot"] = (
        cloud_snapshot_executor.execute_snapshot_publish_v3(
            plan["snapshot_plan"],
            dry_run=True,
            confirm_write=False
        )
    )

    if reports["snapshot"].get("success") is not True:

        raise CloudWorkflowError(
            "Snapshot dry-run failed."
        )

    if reports["snapshot"].get("dry_run") is not True:

        raise CloudWorkflowError(
            "Snapshot dry-run protection failed."
        )

    return {

        "success": True,

        "dry_run": True,

        "production_writes_enabled": False,

        "summary": deepcopy(plan["summary"]),

        "history": reports["history"],

        "predictions": reports["predictions"],

        "snapshot": reports["snapshot"]

    }
