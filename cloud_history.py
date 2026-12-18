import json
import numpy as np
import pandas as pd

import cloud_store


HISTORY_COLUMNS = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    "HTHG",
    "HTAG",
    "HTR",
    "FTHG",
    "FTAG",
    "FTR",
    "HS",
    "AS",
    "HST",
    "AST",
    "HC",
    "AC",
    "HY",
    "AY",
    "Season"
]


NUMERIC_COLUMNS = [
    "HTHG",
    "HTAG",
    "FTHG",
    "FTAG",
    "HS",
    "AS",
    "HST",
    "AST",
    "HC",
    "AC",
    "HY",
    "AY"
]


def build_history_payload_v3(history):

    if not isinstance(history, pd.DataFrame):
        raise TypeError("History must be a DataFrame.")

    if history.columns.duplicated().any():
        raise ValueError("Duplicate columns detected.")

    if set(history.columns) != set(HISTORY_COLUMNS):
        raise ValueError("Invalid historical schema.")

    history = history[HISTORY_COLUMNS].copy()

    if history.isna().any().any():
        raise ValueError("Incomplete historical records.")

    for column in ["HomeTeam", "AwayTeam", "Season"]:

        history[column] = (
            history[column].astype(str).str.strip()
        )

        if history[column].eq("").any():
            raise ValueError("Empty match identity.")

    if history["HomeTeam"].eq(history["AwayTeam"]).any():
        raise ValueError("Invalid team identity.")

    history["Date"] = pd.to_datetime(
        history["Date"],
        format="%Y-%m-%d",
        errors="raise"
    ).dt.strftime("%Y-%m-%d")

    for column in NUMERIC_COLUMNS:

        values = pd.to_numeric(
            history[column],
            errors="raise"
        )

        if not np.isfinite(values.to_numpy()).all():
            raise ValueError("Invalid historical statistics.")

        if values.lt(0).any():
            raise ValueError("Negative historical statistics.")

        if (values % 1 != 0).any():
            raise ValueError("Non-integer historical statistics.")

        history[column] = values

    for result_column, home_column, away_column in [
        ("FTR", "FTHG", "FTAG"),
        ("HTR", "HTHG", "HTAG")
    ]:

        expected = np.where(
            history[home_column] > history[away_column],
            "H",
            np.where(
                history[home_column] < history[away_column],
                "A",
                "D"
            )
        )

        if not history[result_column].eq(expected).all():
            raise ValueError("Inconsistent match result.")

    identity = [
        "Season",
        "Date",
        "HomeTeam",
        "AwayTeam"
    ]

    if history.duplicated(identity).any():
        raise ValueError("Duplicate historical identities.")

    payload = []

    for record in history.to_dict("records"):

        payload.append({
            "season": str(record["Season"]),
            "match_date": record["Date"],
            "home_team": record["HomeTeam"],
            "away_team": record["AwayTeam"],
            "match_data": cloud_store.json_safe(record)
        })

    json.dumps(payload, allow_nan=False)

    return payload


def history_identity(record):

    return (
        str(record["season"]),
        str(record["match_date"]),
        str(record["home_team"]),
        str(record["away_team"])
    )


def normalize_match_data(record):

    data = dict(record["match_data"])

    if set(data) != set(HISTORY_COLUMNS):
        raise ValueError("Invalid stored match schema.")

    data["Date"] = pd.Timestamp(
        data["Date"]
    ).strftime("%Y-%m-%d")

    return data


def plan_history_sync_v3(history, existing_records):

    candidate_records = build_history_payload_v3(history)

    existing = {}

    for record in existing_records:

        key = history_identity(record)

        if key in existing:
            raise ValueError("Duplicate cloud match identity.")

        existing[key] = record

    inserts = []
    conflicts = []
    unchanged = 0

    candidate_keys = set()

    for record in candidate_records:

        key = history_identity(record)
        candidate_keys.add(key)

        if key not in existing:

            inserts.append(record)

        elif (
            normalize_match_data(record)
            == normalize_match_data(existing[key])
        ):

            unchanged += 1

        else:

            conflicts.append(key)

    cloud_only = sorted(
        set(existing) - candidate_keys
    )

    return {
        "inserts": inserts,
        "conflicts": conflicts,
        "cloud_only": cloud_only,
        "insert_count": len(inserts),
        "conflict_count": len(conflicts),
        "cloud_only_count": len(cloud_only),
        "unchanged_count": unchanged,
        "candidate_count": len(candidate_records),
        "existing_count": len(existing),
        "safe_to_insert": len(conflicts) == 0
    }
