
from pathlib import Path
from datetime import datetime, timezone
from io import StringIO
import json
import os
import tempfile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent

SNAPSHOT_FILE = (
    PROJECT_ROOT
    / "data"
    / "published"
    / "latest_predictions.json"
)

SNAPSHOT_VERSION = 1


def build_snapshot_payload(
    dashboard,
    public_columns,
    season_start
):
    """Build a snapshot in memory without writing to disk."""

    if not isinstance(dashboard, pd.DataFrame):
        raise TypeError("Dashboard must be a DataFrame.")

    if dashboard.empty:
        raise ValueError("Cannot publish empty predictions.")

    public_columns = list(public_columns)

    if not public_columns:
        raise ValueError("No public columns selected.")

    if len(set(public_columns)) != len(public_columns):
        raise ValueError("Duplicate public columns.")

    missing = [
        col for col in public_columns
        if col not in dashboard.columns
    ]

    if missing:
        raise ValueError(
            f"Missing public columns: {missing}"
        )

    forbidden = [
        "password", "secret", "token",
        "apikey", "credential", "authorization"
    ]

    for col in public_columns:

        normalized = "".join(
            ch for ch in str(col).lower()
            if ch.isalnum()
        )

        if any(word in normalized for word in forbidden):
            raise ValueError("Sensitive column rejected.")

    public_dashboard = dashboard[
        public_columns
    ].copy()

    if "MatchID" not in public_dashboard.columns:
        raise ValueError("MatchID is required.")

    if public_dashboard["MatchID"].isna().any():
        raise ValueError("Missing match IDs.")

    if public_dashboard["MatchID"].duplicated().any():
        raise ValueError("Duplicate match IDs.")

    if "PublishedUTC" in dashboard.columns:

        _publication_values = dashboard["PublishedUTC"]

        if _publication_values.empty:
            raise ValueError(
                "Cannot reuse timestamp from an empty dashboard."
            )

        if _publication_values.isna().any():
            raise ValueError(
                "Dashboard contains missing publication timestamps."
            )

        _parsed_publication = []

        for _value in _publication_values:

            _timestamp = pd.Timestamp(_value)

            if pd.isna(_timestamp):
                raise ValueError(
                    "Invalid publication timestamp."
                )

            if _timestamp.tzinfo is None:
                raise ValueError(
                    "Publication timestamp must be timezone-aware."
                )

            _parsed_publication.append(
                _timestamp.tz_convert("UTC")
            )

        if len(set(_parsed_publication)) != 1:
            raise ValueError(
                "Dashboard publication timestamps are inconsistent."
            )

        published_at = _parsed_publication[0].isoformat()

        # Serialize the exact same ISO timestamp as a string. Pandas
        # otherwise defaults to millisecond precision for datetime columns.
        if "PublishedUTC" in public_dashboard.columns:
            public_dashboard["PublishedUTC"] = published_at

    else:

        published_at = datetime.now(
            timezone.utc
        ).isoformat()

    payload = {
        "snapshot_version": SNAPSHOT_VERSION,
        "model_version": "3.0",
        "season_start": int(season_start),
        "published_at_utc": published_at,
        "prediction_count": len(public_dashboard),
        "dashboard": json.loads(
            public_dashboard.to_json(
                orient="table",
                date_format="iso",
                index=False,
                double_precision=15
            )
        )
    }

    return payload


def save_snapshot(
    dashboard,
    public_columns,
    season_start,
    snapshot_file=None
):
    path = (
        Path(snapshot_file)
        if snapshot_file is not None
        else SNAPSHOT_FILE
    )

    payload = build_snapshot_payload(
        dashboard, public_columns, season_start
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False
        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

            json.dump(
                payload,
                temporary_file,
                ensure_ascii=False,
                allow_nan=False
            )

            temporary_file.flush()

            os.fsync(
                temporary_file.fileno()
            )

        os.replace(
            temporary_path,
            path
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

    return {
        "saved": True,
        "prediction_count": payload["prediction_count"],
        "published_at_utc": payload["published_at_utc"]
    }


def load_snapshot(snapshot_file=None):

    path = (
        Path(snapshot_file)
        if snapshot_file is not None
        else SNAPSHOT_FILE
    )

    if not path.exists():
        return None

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        payload = json.load(file)

    if payload["snapshot_version"] != SNAPSHOT_VERSION:
        raise ValueError("Unsupported snapshot version.")

    timestamp = datetime.fromisoformat(
        payload["published_at_utc"]
    )

    if timestamp.tzinfo is None:
        raise ValueError("Invalid publication timestamp.")

    dashboard = pd.read_json(
        StringIO(
            json.dumps(payload["dashboard"])
        ),
        orient="table"
    )

    if len(dashboard) != payload["prediction_count"]:
        raise ValueError("Snapshot count mismatch.")

    if dashboard.empty:
        raise ValueError("Snapshot is empty.")

    if "MatchID" not in dashboard.columns:
        raise ValueError("Missing MatchID column.")

    if dashboard["MatchID"].isna().any():
        raise ValueError("Missing snapshot match IDs.")

    if dashboard["MatchID"].duplicated().any():
        raise ValueError("Duplicate snapshot matches.")

    return {
        "dashboard": dashboard,
        "model_version": payload["model_version"],
        "season_start": payload["season_start"],
        "published_at_utc": payload["published_at_utc"],
        "prediction_count": payload["prediction_count"]
    }
