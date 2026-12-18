
import json
from pathlib import Path

import pandas as pd
import cloud_store


PROJECT_ROOT = Path(__file__).resolve().parent

HISTORY_COLUMNS = [
    "Date", "HomeTeam", "AwayTeam",
    "HTHG", "HTAG", "HTR",
    "FTHG", "FTAG", "FTR",
    "HS", "AS", "HST", "AST",
    "HC", "AC", "HY", "AY", "Season"
]

PREDICTION_COLUMNS = [
    "MatchID",
    "Season",
    "Matchday",
    "KickoffUTC",
    "PredictionTimestampUTC",
    "ModelVersion",
    "HomeTeam",
    "AwayTeam",
    "HomeWinProbability",
    "DrawProbability",
    "AwayWinProbability",
    "StandardPrediction",
    "DrawSensitivePrediction",
    "Confidence",
    "SelectedConfidence",
    "ExpectedHomeGoals",
    "ExpectedAwayGoals",
    "MostLikelyScore",
    "Over25Probability",
    "BTTSProbability",
    "ActualHomeGoals",
    "ActualAwayGoals",
    "ActualResult",
    "StandardCorrect",
    "DrawSensitiveCorrect",
    "MatchStatus",
    "ResultUpdatedUTC"
]


def _read_verified_records(table):

    expected_before = cloud_store.count_cloud_records(
        table
    )

    records = cloud_store.read_cloud_records(
        table,
        page_size=500
    )

    expected_after = cloud_store.count_cloud_records(
        table
    )

    if not (
        len(records)
        == expected_before
        == expected_after
    ):
        raise ValueError(
            f"Incomplete or changing cloud data: {table}"
        )

    return records


def _restore_dataframe(
    records,
    payload_column,
    expected_columns
):

    payloads = []

    for record in records:

        payload = record.get(payload_column)

        if not isinstance(payload, dict):
            raise ValueError(
                "Invalid cloud record payload"
            )

        missing = set(expected_columns) - set(payload)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        payloads.append(payload)

    return pd.DataFrame(
        payloads,
        columns=expected_columns
    )


def load_cloud_history_v3():

    records = _read_verified_records(
        "historical_matches"
    )

    history = _restore_dataframe(
        records,
        "match_data",
        HISTORY_COLUMNS
    )

    if history.empty:
        raise ValueError(
            "Cloud historical database is empty"
        )

    identity_columns = [
        "Season",
        "Date",
        "HomeTeam",
        "AwayTeam"
    ]

    if history[identity_columns].isna().any().any():
        raise ValueError(
            "Missing historical identity"
        )

    history["Date"] = pd.to_datetime(
        history["Date"],
        format="mixed",
        errors="raise"
    )

    if history.duplicated(identity_columns).any():
        raise ValueError(
            "Duplicate historical identities"
        )

    return history.sort_values(
        ["Date", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)


def load_cloud_prediction_history_v3():

    records = _read_verified_records(
        "prediction_history"
    )

    predictions = _restore_dataframe(
        records,
        "prediction_data",
        PREDICTION_COLUMNS
    )

    if predictions.empty:
        return predictions

    identity_columns = [
        "MatchID",
        "ModelVersion"
    ]

    if predictions[identity_columns].isna().any().any():
        raise ValueError(
            "Missing prediction identity"
        )

    if predictions.duplicated(identity_columns).any():
        raise ValueError(
            "Duplicate prediction identities"
        )

    kickoff = pd.to_datetime(
        predictions["KickoffUTC"],
        utc=True,
        format="mixed",
        errors="raise"
    )

    created = pd.to_datetime(
        predictions["PredictionTimestampUTC"],
        utc=True,
        format="mixed",
        errors="raise"
    )

    if kickoff.isna().any() or created.isna().any():
        raise ValueError(
            "Missing prediction timestamp"
        )

    if not (created < kickoff).all():
        raise ValueError(
            "Invalid pre-kickoff prediction timestamp"
        )

    return predictions.sort_values(
        ["MatchID", "ModelVersion"]
    ).reset_index(drop=True)


def load_cloud_snapshot_v3(season_start=2026):

    records = _read_verified_records(
        "published_snapshots"
    )

    matches = [
        row for row in records
        if int(row["season_start"]) == int(season_start)
    ]

    if not matches:
        return None

    if len(matches) != 1:
        raise ValueError(
            "Duplicate cloud snapshots"
        )

    snapshot = matches[0]["snapshot_data"]

    if not isinstance(snapshot, dict):
        raise ValueError(
            "Invalid snapshot payload"
        )

    required = {
        "snapshot_version",
        "model_version",
        "season_start",
        "published_at_utc",
        "prediction_count",
        "dashboard"
    }

    if not required.issubset(snapshot):
        raise ValueError(
            "Incomplete snapshot"
        )

    if int(snapshot["season_start"]) != int(season_start):
        raise ValueError(
            "Snapshot season mismatch"
        )

    dashboard = snapshot["dashboard"]

    if not isinstance(dashboard, dict):
        raise ValueError(
            "Invalid snapshot dashboard"
        )

    if not {"schema", "data"}.issubset(dashboard):
        raise ValueError(
            "Invalid dashboard structure"
        )

    if len(dashboard["data"]) != int(
        snapshot["prediction_count"]
    ):
        raise ValueError(
            "Snapshot prediction count mismatch"
        )

    return snapshot

