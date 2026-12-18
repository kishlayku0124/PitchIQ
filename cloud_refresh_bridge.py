"""Read-only bridge from the existing PitchIQ workflow to the cloud planner.

It does not run the prediction pipeline or publish any records. Pass a fresh
workflow result and cloud state already fetched by the caller.
"""
from datetime import datetime, timezone
from copy import deepcopy

import pandas as pd

import cloud_writer
import cloud_workflow
import cloud_snapshot
import snapshot_store
import data_engine


def prepare_cloud_refresh_from_workflow_v3(
    workflow_output,
    existing_history_records,
    existing_predictions,
    existing_snapshot_record=None,
    season_start=2026,
    now=None,
):
    now = datetime.now(timezone.utc) if now is None else now
    now = cloud_snapshot.parse_utc(now)
    # cloud_workflow expects a timezone-aware object with isoformat().
    refresh = workflow_output["refresh"]
    dashboard = workflow_output["dashboard"].copy(deep=True)
    new_records = workflow_output["new_records"].copy(deep=True)
    existing = existing_predictions.copy(deep=True)

    cloud_writer.validate_schema(existing)
    cloud_writer.validate_schema(new_records)

    if dashboard.empty or new_records.empty:
        raise ValueError("No upcoming predictions to publish.")
    versions = new_records["ModelVersion"].map(lambda v: str(v).strip())
    if not versions.eq("3.0").all():
        raise ValueError("Unexpected incoming model version.")

    # Preserve the original stored V3 predictions, synchronizing results
    # using the same in-memory method as the established local workflow.
    mask = existing["ModelVersion"].map(lambda v: str(v).strip()).eq("3.0")
    existing_v3 = existing.loc[mask].copy(deep=True)
    synced_v3, result_report = data_engine.synchronize_prediction_results_v3(
        prediction_history=existing_v3.copy(deep=True),
        api_data=refresh["fixtures"].copy(deep=True),
    )
    cloud_writer.validate_schema(synced_v3)

    def identities(frame):
        return {
            cloud_writer.prediction_identity(row)
            for row in frame.to_dict("records")
        }

    if identities(synced_v3) != identities(existing_v3):
        raise ValueError("Result synchronization changed prediction identities.")

    existing_ids = identities(existing)
    is_new = [
        cloud_writer.prediction_identity(row) not in existing_ids
        for row in new_records.to_dict("records")
    ]
    # Existing fixtures use original cloud predictions, never fresh estimates.
    incoming = pd.concat(
        [existing.loc[~mask], synced_v3, new_records.loc[is_new]],
        ignore_index=True,
    )
    cloud_writer.validate_schema(incoming)

    # Use the record's actual fixture kickoff, with an explicit timezone.
    # No independent timestamp creation inside the snapshot serializer.
    if dashboard["MatchID"].isna().any() or dashboard["MatchID"].duplicated().any():
        raise ValueError("Invalid dashboard match identities.")
    record_lookup = new_records.set_index("MatchID")
    if set(dashboard["MatchID"]) != set(record_lookup.index):
        raise ValueError("Dashboard and eligible tracking records differ.")
    dashboard["Kickoff IST"] = [
        cloud_snapshot.parse_utc(record_lookup.loc[mid, "KickoffUTC"])
        .tz_convert("Asia/Kolkata").isoformat()
        for mid in dashboard["MatchID"]
    ]
    dashboard["PublishedUTC"] = now.isoformat()
    dashboard["SnapshotSeason"] = int(season_start)

    payload = snapshot_store.build_snapshot_payload(
        dashboard,
        cloud_snapshot.PUBLIC_COLUMNS,
        season_start,
    )

    plan = cloud_workflow.prepare_cloud_refresh_v3(
        history=refresh["history"],
        existing_history_records=existing_history_records,
        existing_predictions=existing,
        incoming_predictions=incoming,
        snapshot_payload=payload,
        existing_snapshot_record=existing_snapshot_record,
        season_start=season_start,
        now=now,
    )
    cloud_workflow.validate_cloud_refresh_plan_v3(plan)
    return {"plan": plan, "result_report": deepcopy(result_report)}


def dry_run_cloud_refresh_from_workflow_v3(*args, **kwargs):
    prepared = prepare_cloud_refresh_from_workflow_v3(*args, **kwargs)
    report = cloud_workflow.execute_cloud_refresh_v3(
        prepared["plan"], dry_run=True, confirm_write=False
    )
    if (
        report.get("success") is not True
        or report.get("dry_run") is not True
        or report.get("production_writes_enabled") is not False
    ):
        raise RuntimeError("Cloud dry-run protection failed.")
    return {**prepared, "report": report}
