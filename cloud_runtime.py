"""Cloud-first PitchIQ refresh, with no local CSV persistence."""
from copy import deepcopy
import os

import pandas as pd

import cloud_adapter
import cloud_atomic
import cloud_refresh_bridge
import cloud_writer
import data_engine
import workflow


def restore_cloud_inputs_v3(baseline):
    """Restore the precise cloud baseline already read for this transaction."""
    history = cloud_adapter._restore_dataframe(
        baseline["historical_matches"], "match_data", cloud_adapter.HISTORY_COLUMNS
    )
    if history.empty:
        raise ValueError("Cloud historical database is empty.")
    history["Date"] = pd.to_datetime(history["Date"], format="mixed", errors="raise")
    history = history.sort_values(["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)
    predictions = cloud_adapter._restore_dataframe(
        baseline["prediction_history"], "prediction_data", cloud_adapter.PREDICTION_COLUMNS
    )
    cloud_writer.validate_schema(predictions)
    snapshots = [
        row for row in baseline["published_snapshots"]
        if int(row["season_start"]) == 2026
    ]
    if len(snapshots) > 1:
        raise ValueError("Duplicate cloud snapshots.")
    return history, predictions, deepcopy(snapshots[0]) if snapshots else None


def prepare_cloud_runtime_v3(*, api_key=None, number_of_matches=10,
                             season_start=2026, calibrated=None, baseline=None):
    """Read cloud data once and generate a plan using one fresh football fetch."""
    if season_start != 2026:
        raise ValueError("Cloud refresh supports season 2026/27.")
    if type(number_of_matches) is not int or not 1 <= number_of_matches <= 20:
        raise ValueError("Select between 1 and 20 fixtures.")
    baseline = cloud_atomic.read_cloud_state_v3() if baseline is None else deepcopy(baseline)
    cloud_atomic.production_gate_enabled_v3(baseline)  # also validates raw baseline
    history, predictions, existing_snapshot = restore_cloud_inputs_v3(baseline)

    # Do not configure or use the local CSV history for this run.
    data_engine.configure_api_v3(api_key)
    v3 = predictions.loc[predictions["ModelVersion"].map(str).eq("3.0")].copy(deep=True)
    result = workflow.run_football_workflow_v3(
        number_of_matches=number_of_matches,
        season_start=season_start,
        calibrated=calibrated,
        save_predictions=False,
        history_override=history,
        persist_history=False,
        prediction_history_override=v3,
    )
    if result["refresh"]["report"]["Database Saved"] is not False:
        raise RuntimeError("Unexpected local history persistence.")
    if result["save_report"]["Database Saved"] is not False:
        raise RuntimeError("Unexpected local prediction persistence.")

    prepared = cloud_refresh_bridge.prepare_cloud_refresh_from_workflow_v3(
        result,
        existing_history_records=baseline["historical_matches"],
        existing_predictions=predictions,
        existing_snapshot_record=existing_snapshot,
        season_start=season_start,
    )
    plan = prepared["plan"]
    # Verify that the exact baseline and plan can construct a guarded request.
    payload = cloud_atomic.prepare_guarded_request_v3(plan, baseline)
    return {
        "baseline": baseline,
        "plan": plan,
        "workflow": result,
        "snapshot": payload["p_snapshot"],
    }


def execute_cloud_runtime_v3(prepared, *, dry_run=True, confirm_write=False):
    """Execute the previously prepared plan against its unchanged raw baseline."""
    report = cloud_atomic.execute_guarded_refresh_v3(
        prepared["plan"], prepared["baseline"],
        dry_run=dry_run, confirm_write=confirm_write,
    )
    return {
        "workflow": prepared["workflow"],
        "snapshot": deepcopy(prepared["snapshot"]),
        "summary": deepcopy(prepared["plan"]["summary"]),
        "report": report,
        "committed": not report["dry_run"] and not report["rolled_back"],
    }


def run_cloud_runtime_v3(*, api_key=None, number_of_matches=10,
                         season_start=2026, calibrated=None, dry_run=True,
                         confirm_write=False):
    """Cloud-first refresh entry point; default is rollback only."""
    if type(dry_run) is not bool or type(confirm_write) is not bool or dry_run == confirm_write:
        raise ValueError("Invalid write confirmation flags.")
    if not dry_run and os.getenv(cloud_atomic.WRITE_ENV) != "true":
        raise cloud_atomic.AtomicRefreshError("Python production refresh is disabled.")
    baseline = cloud_atomic.read_cloud_state_v3()
    if not dry_run and not cloud_atomic.production_gate_enabled_v3(baseline):
        raise cloud_atomic.AtomicRefreshError("Database production gate is disabled.")
    prepared = prepare_cloud_runtime_v3(
        api_key=api_key, number_of_matches=number_of_matches,
        season_start=season_start, calibrated=calibrated, baseline=baseline,
    )
    return execute_cloud_runtime_v3(prepared, dry_run=dry_run, confirm_write=confirm_write)
