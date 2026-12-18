
import os
import sys
import traceback
from pathlib import Path


def main():
    os.environ["PITCHIQ_STORAGE_MODE"] = "cloud"
    os.environ["PITCHIQ_ENABLE_PRODUCTION_REFRESH"] = "false"

    required = (
        "SUPABASE_URL",
        "SUPABASE_SECRET_KEY",
        "FOOTBALL_DATA_API_KEY",
    )

    for name in required:
        if not os.getenv(name, "").strip():
            raise RuntimeError(f"Missing configuration: {name}")

    import cloud_atomic
    import cloud_runtime

    print("PITCHIQ V3 - AUTOMATED VALIDATION")

    baseline = cloud_atomic.read_cloud_state_v3()

    if cloud_atomic.production_gate_enabled_v3(baseline):
        raise RuntimeError("Production gate must remain disabled.")

    prepared = cloud_runtime.prepare_cloud_runtime_v3(
        api_key=os.environ["FOOTBALL_DATA_API_KEY"],
        number_of_matches=10,
        season_start=2026,
        baseline=baseline,
    )

    result = cloud_runtime.execute_cloud_runtime_v3(
        prepared,
        dry_run=True,
        confirm_write=False,
    )

    report = result["report"]

    expected = {
        "success": True,
        "dry_run": True,
        "rolled_back": True,
        "production_writes_enabled": False,
    }

    for key, value in expected.items():
        if report.get(key) is not value:
            raise RuntimeError("Unexpected transaction status.")

    if result.get("committed") is not False:
        raise RuntimeError("Unexpected commit status.")

    after = cloud_atomic.read_cloud_state_v3()

    if after != baseline:
        raise RuntimeError("Cloud database changed during validation.")

    print("\nDATABASE INTEGRITY")

    for table, records in after.items():
        print(f"{table}: {len(records)} records - UNCHANGED")

    print("\nATOMIC EXECUTION REPORT")

    for key in expected:
        print(f"{key}: {report[key]}")

    print("\nAUTOMATED CLOUD VALIDATION PASSED!")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Validation failed: {type(error).__name__}")

        for frame in traceback.extract_tb(error.__traceback__):
            print(f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})")

        sys.exit(1)
