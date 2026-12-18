
import os
import sys
import re
import hashlib
import hmac
import traceback

from pathlib import Path

import requests

import cloud_atomic
import cloud_runtime
import cloud_store


MANUAL_GATE = "atomic_write_authorization_v3:2026"
SCHEDULE_GATE = "scheduled_refresh_authorization_v3:2026"
REFRESH_KEY = "last_successful_refresh_v3:2026"


class RefreshError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise RefreshError(message)


def main():

    os.environ["PITCHIQ_STORAGE_MODE"] = "cloud"

    # The existing manual publication path remains disabled.
    os.environ["PITCHIQ_ENABLE_PRODUCTION_REFRESH"] = "false"

    mode = os.getenv("PITCHIQ_REFRESH_MODE", "validate")

    require(
        mode in ("validate", "publish"),
        "Invalid refresh mode"
    )

    publish = mode == "publish"

    required = (
        "SUPABASE_URL",
        "SUPABASE_SECRET_KEY",
        "FOOTBALL_DATA_API_KEY",
        "PITCHIQ_SCHEDULER_TOKEN"
    )

    for name in required:
        require(
            bool(os.getenv(name, "").strip()),
            f"Missing configuration: {name}"
        )

    token = os.environ["PITCHIQ_SCHEDULER_TOKEN"]

    require(
        re.fullmatch(r"[0-9a-f]{64}", token) is not None,
        "Invalid scheduler token format"
    )

    print("PITCHIQ V3 - SCHEDULED CLOUD REFRESH")
    print("Execution mode:", mode)

    baseline = cloud_atomic.read_cloud_state_v3()

    metadata = {
        row["metadata_key"]: row
        for row in baseline["refresh_metadata"]
    }

    require(
        MANUAL_GATE not in metadata,
        "Manual production gate must remain closed"
    )

    config = metadata.get(
        SCHEDULE_GATE, {}
    ).get("metadata_value", {})

    require(
        config.get("enabled") is True,
        "Scheduled authorization is disabled"
    )

    token_hash = hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()

    require(
        hmac.compare_digest(
            str(config.get("token_hash", "")),
            token_hash
        ),
        "Scheduler token verification failed"
    )

    print("Scheduler authorization: VERIFIED")

    prepared = cloud_runtime.prepare_cloud_runtime_v3(
        api_key=os.environ["FOOTBALL_DATA_API_KEY"],
        number_of_matches=10,
        season_start=2026,
        baseline=baseline
    )

    payload = cloud_atomic.prepare_guarded_request_v3(
        prepared["plan"],
        baseline
    )

    url, secret = cloud_store.get_cloud_config()

    endpoint = (
        url + "/rest/v1/rpc/pitchiq_scheduled_refresh_v3"
    )

    headers = {
        "apikey": secret,
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    expected = {
        "historical_inserts": len(payload["p_history_inserts"]),
        "prediction_inserts": len(payload["p_prediction_inserts"]),
        "prediction_updates": len(payload["p_prediction_updates"]),
        "prediction_count": payload["p_snapshot"]["prediction_count"],
        "snapshot_action": prepared["plan"]["snapshot_plan"]["action"]
    }

    def execute(dry_run):

        request_body = dict(payload)

        request_body.update({
            "p_token": None if dry_run else token,
            "p_dry_run": dry_run,
            "p_confirm_write": not dry_run
        })

        try:
            response = requests.post(
                endpoint,
                headers=headers,
                json=request_body,
                timeout=120,
                allow_redirects=False
            )
        except requests.RequestException:
            raise RefreshError(
                "Connection failed. Verify database state before retrying."
            ) from None

        require(
            response.status_code == 200,
            f"RPC failed: HTTP {response.status_code}. "
            "Verify database state before retrying."
        )

        report = response.json()

        require(
            report.get("success") is True
            and report.get("dry_run") is dry_run
            and report.get("rolled_back") is dry_run
            and report.get("scheduled_execution") is True
            and report.get("production_writes_enabled") is (not dry_run),
            "Unexpected execution status"
        )

        for key, value in expected.items():
            require(
                report.get(key) == value,
                f"Execution report mismatch: {key}"
            )

        if not dry_run:
            require(
                report.get("temporary_gate_closed") is True,
                "Temporary gate cleanup not confirmed"
            )

        return report

    # Always validate the exact plan before attempting publication.

    execute(dry_run=True)

    require(
        cloud_atomic.read_cloud_state_v3() == baseline,
        "Database changed during dry-run validation"
    )

    print("Scheduled dry run: PASSED")
    print("Database integrity: VERIFIED")

    if not publish:
        print("AUTOMATED VALIDATION PASSED!")
        return

    # Execute the same validated plan, once only.

    report = execute(dry_run=False)

    after = cloud_atomic.read_cloud_state_v3()

    after_metadata = {
        row["metadata_key"]: row
        for row in after["refresh_metadata"]
    }

    require(
        MANUAL_GATE not in after_metadata,
        "Manual gate cleanup failed"
    )

    require(
        after_metadata.get(SCHEDULE_GATE) == metadata[SCHEDULE_GATE],
        "Scheduler authorization changed unexpectedly"
    )

    require(
        len(after["historical_matches"])
        == len(baseline["historical_matches"])
        + expected["historical_inserts"],
        "Historical record count mismatch"
    )

    require(
        len(after["prediction_history"])
        == len(baseline["prediction_history"])
        + expected["prediction_inserts"],
        "Prediction record count mismatch"
    )

    snapshots = [
        row for row in after["published_snapshots"]
        if int(row["season_start"]) == 2026
    ]

    require(
        len(snapshots) == 1
        and snapshots[0]["snapshot_data"] == payload["p_snapshot"],
        "Published snapshot verification failed"
    )

    refresh = after_metadata.get(
        REFRESH_KEY, {}
    ).get("metadata_value", {})

    for key, value in expected.items():
        require(
            refresh.get(key) == value,
            f"Refresh metadata mismatch: {key}"
        )

    print("\nPRODUCTION EXECUTION REPORT")

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nDATABASE RECORD COUNTS")

    for table, records in after.items():
        print(f"{table}: {len(records)}")

    print("\nPublished snapshot: VERIFIED")
    print("Refresh metadata: VERIFIED")
    print("Manual production gate: CLOSED")
    print("SCHEDULED PRODUCTION PUBLICATION SUCCESSFUL!")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:

        print(f"Refresh failed: {type(error).__name__}")

        if isinstance(error, RefreshError):
            print(str(error))

        for frame in traceback.extract_tb(error.__traceback__):
            print(
                f"{Path(frame.filename).name}:"
                f"{frame.lineno} ({frame.name})"
            )

        sys.exit(1)
