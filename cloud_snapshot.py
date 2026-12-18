
import json

from io import StringIO
from copy import deepcopy

import numpy as np
import pandas as pd


PUBLIC_COLUMNS = [
    "MatchID",
    "Home Team",
    "Away Team",
    "Home Win (%)",
    "Draw (%)",
    "Away Win (%)",
    "Standard Prediction",
    "Draw Sensitive Prediction",
    "Selected Confidence (%)",
    "Expected Home Goals",
    "Expected Away Goals",
    "Most Likely Score",
    "Over 2.5 Goals (%)",
    "BTTS (%)",
    "Kickoff IST",
    "PublishedUTC",
    "SnapshotSeason",
]


PROBABILITY_COLUMNS = [
    "Home Win (%)",
    "Draw (%)",
    "Away Win (%)",
    "Selected Confidence (%)",
    "Over 2.5 Goals (%)",
    "BTTS (%)",
]


def parse_utc(value):

    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):
        raise ValueError("Missing timestamp.")

    if timestamp.tzinfo is None:
        raise ValueError("Timezone is required.")

    return timestamp.tz_convert("UTC")


def parse_utc_series(values):

    return pd.Series(
        [parse_utc(value) for value in values],
        index=values.index,
        dtype="datetime64[ns, UTC]"
    )


def validate_snapshot_v3(
    payload,
    season_start=2026,
    now=None,
    require_upcoming=True
):

    now = (
        pd.Timestamp.now(tz="UTC")
        if now is None
        else parse_utc(now)
    )

    if not isinstance(payload, dict):
        raise TypeError("Snapshot must be a dictionary.")

    required = {
        "snapshot_version",
        "model_version",
        "season_start",
        "published_at_utc",
        "prediction_count",
        "dashboard",
    }

    if set(payload) != required:
        raise ValueError("Invalid snapshot fields.")

    if payload["snapshot_version"] != 1:
        raise ValueError("Unsupported snapshot version.")

    if str(payload["model_version"]) != "3.0":
        raise ValueError("Unexpected model version.")

    if int(payload["season_start"]) != int(season_start):
        raise ValueError("Snapshot season mismatch.")

    published = parse_utc(
        payload["published_at_utc"]
    )

    if published > now:
        raise ValueError("Future publication timestamp.")

    dashboard = pd.read_json(
        StringIO(json.dumps(payload["dashboard"])),
        orient="table"
    )

    if list(dashboard.columns) != PUBLIC_COLUMNS:
        raise ValueError("Dashboard schema mismatch.")

    if len(dashboard) != int(payload["prediction_count"]):
        raise ValueError("Prediction count mismatch.")

    if dashboard.empty:
        raise ValueError("Empty snapshot cannot be published.")

    if dashboard.isna().any().any():
        raise ValueError("Snapshot contains missing values.")

    ids = pd.to_numeric(
        dashboard["MatchID"],
        errors="raise"
    )

    if (
        not np.isfinite(ids).all()
        or (ids <= 0).any()
        or (ids % 1 != 0).any()
    ):
        raise ValueError("Invalid match identity.")

    if ids.duplicated().any():
        raise ValueError("Duplicate snapshot matches.")

    for column in ["Home Team", "Away Team"]:

        if dashboard[column].astype(str).str.strip().eq("").any():
            raise ValueError("Missing team name.")

    if (
        dashboard["Home Team"].str.strip().str.casefold()
        == dashboard["Away Team"].str.strip().str.casefold()
    ).any():
        raise ValueError("Invalid team pairing.")

    seasons = pd.to_numeric(
        dashboard["SnapshotSeason"],
        errors="raise"
    )

    if not seasons.eq(int(season_start)).all():
        raise ValueError("Dashboard season mismatch.")

    for column in PROBABILITY_COLUMNS:

        values = pd.to_numeric(
            dashboard[column],
            errors="raise"
        )

        if not np.isfinite(values).all():
            raise ValueError("Non-finite probability.")

        if not values.between(0, 100).all():
            raise ValueError("Probability outside valid range.")

    probabilities = dashboard[
        ["Home Win (%)", "Draw (%)", "Away Win (%)"]
    ].apply(pd.to_numeric, errors="raise")

    if not np.allclose(
        probabilities.sum(axis=1),
        100,
        atol=0.15,
        rtol=0
    ):
        raise ValueError("Outcome probabilities do not sum to 100.")

    for column in [
        "Expected Home Goals",
        "Expected Away Goals"
    ]:

        goals = pd.to_numeric(
            dashboard[column],
            errors="raise"
        )

        if (
            not np.isfinite(goals).all()
            or (goals < 0).any()
        ):
            raise ValueError("Invalid expected goals.")

    kickoff = parse_utc_series(
        dashboard["Kickoff IST"]
    )

    row_publication = parse_utc_series(
        dashboard["PublishedUTC"]
    )

    if not row_publication.lt(kickoff).all():
        raise ValueError("Post-kickoff publication detected.")

    if not row_publication.le(published).all():
        raise ValueError("Inconsistent publication timestamp.")

    if not kickoff.gt(published).all():
        raise ValueError("Snapshot published after kickoff.")

    if require_upcoming and not kickoff.gt(now).all():
        raise ValueError("Snapshot contains expired fixtures.")

    json.dumps(payload, allow_nan=False)

    return dashboard.copy(deep=True)


def build_snapshot_record_v3(
    payload,
    season_start=2026,
    now=None
):

    validate_snapshot_v3(
        payload,
        season_start=season_start,
        now=now,
        require_upcoming=True
    )

    return {
        "season_start": int(season_start),
        "model_version": str(payload["model_version"]),
        "snapshot_data": deepcopy(payload),
        "published_at": parse_utc(
            payload["published_at_utc"]
        ).isoformat(),
    }


def plan_snapshot_publish_v3(
    payload,
    existing_record=None,
    season_start=2026,
    now=None
):

    record = build_snapshot_record_v3(
        payload,
        season_start=season_start,
        now=now
    )

    if existing_record is None:

        return {
            "action": "insert",
            "safe_to_publish": True,
            "record": record,
        }

    if int(existing_record["season_start"]) != int(season_start):
        raise ValueError("Existing record season mismatch.")

    existing_payload = existing_record["snapshot_data"]

    old_timestamp = parse_utc(
        existing_payload["published_at_utc"]
    )

    new_timestamp = parse_utc(
        payload["published_at_utc"]
    )

    if new_timestamp < old_timestamp:
        raise ValueError("Outdated snapshot replacement blocked.")

    if new_timestamp == old_timestamp:

        old_content = json.dumps(
            existing_payload,
            sort_keys=True,
            allow_nan=False
        )

        new_content = json.dumps(
            payload,
            sort_keys=True,
            allow_nan=False
        )

        if old_content != new_content:
            raise ValueError("Conflicting snapshot timestamp.")

        return {
            "action": "unchanged",
            "safe_to_publish": False,
            "record": None,
        }

    return {
        "action": "replace",
        "safe_to_publish": True,
        "record": record,
    }
