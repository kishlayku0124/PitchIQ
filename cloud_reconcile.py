
import json
import numpy as np
import pandas as pd

from copy import deepcopy
from io import StringIO


class ReconciliationError(ValueError):
    pass


PROBABILITY_MAPPING = {
    "Home Win (%)": "HomeWinProbability",
    "Draw (%)": "DrawProbability",
    "Away Win (%)": "AwayWinProbability",
    "Selected Confidence (%)": "SelectedConfidence",
    "Over 2.5 Goals (%)": "Over25Probability",
    "BTTS (%)": "BTTSProbability"
}


NUMERIC_MAPPING = {
    "Expected Home Goals": "ExpectedHomeGoals",
    "Expected Away Goals": "ExpectedAwayGoals"
}


TEXT_MAPPING = {
    "Standard Prediction": "StandardPrediction",
    "Draw Sensitive Prediction": "DrawSensitivePrediction",
    "Most Likely Score": "MostLikelyScore"
}


def require(condition, message):

    if not condition:
        raise ReconciliationError(message)


def parse_utc(value):

    timestamp = pd.Timestamp(value)

    require(
        pd.notna(timestamp),
        "Missing timestamp."
    )

    require(
        timestamp.tzinfo is not None,
        "Timezone information is required."
    )

    return timestamp.tz_convert("UTC")


def normalize_match_ids(values):

    numeric = pd.to_numeric(
        values,
        errors="raise"
    )

    require(
        numeric.notna().all(),
        "Missing match identity."
    )

    require(
        np.isfinite(numeric.to_numpy()).all(),
        "Invalid match identity."
    )

    require(
        ((numeric > 0) & (numeric % 1 == 0)).all(),
        "Match identities must be positive integers."
    )

    return numeric.astype("int64")


def prepare_authoritative_records_v3(
    existing_predictions,
    new_predictions=None
):

    existing = existing_predictions.copy(deep=True)

    frames = [existing]

    if new_predictions is not None:
        frames.append(
            new_predictions.copy(deep=True)
        )

    records = pd.concat(
        frames,
        ignore_index=True
    )

    required_columns = {
        "MatchID",
        "ModelVersion"
    }

    require(
        required_columns.issubset(records.columns),
        "Prediction identity fields are missing."
    )

    records["MatchID"] = normalize_match_ids(
        records["MatchID"]
    )

    require(
        records["ModelVersion"].notna().all(),
        "Missing model version."
    )

    records["ModelVersion"] = (
        records["ModelVersion"].astype(str)
    )

    require(
        not records.duplicated(
            ["MatchID", "ModelVersion"]
        ).any(),
        "Duplicate authoritative prediction identity."
    )

    return records


def reconcile_dashboard_v3(
    dashboard,
    authoritative_predictions,
    model_version="3.0",
    now=None
):

    current_time = (
        pd.Timestamp.now(tz="UTC")
        if now is None
        else parse_utc(now)
    )

    output = dashboard.copy(deep=True)

    require(
        not output.empty,
        "Empty dashboard."
    )

    required_dashboard = {
        "MatchID",
        "Home Team",
        "Away Team",
        "Kickoff IST",
        "PublishedUTC"
    }

    required_dashboard.update(PROBABILITY_MAPPING)
    required_dashboard.update(NUMERIC_MAPPING)
    required_dashboard.update(TEXT_MAPPING)

    require(
        required_dashboard.issubset(output.columns),
        "Invalid dashboard schema."
    )

    ids = normalize_match_ids(output["MatchID"])

    require(
        ids.is_unique,
        "Duplicate dashboard identities."
    )

    records = prepare_authoritative_records_v3(
        authoritative_predictions
    )

    records = records[
        records["ModelVersion"] == str(model_version)
    ].copy()

    required_records = {
        "MatchID",
        "HomeTeam",
        "AwayTeam",
        "KickoffUTC",
        "PredictionTimestampUTC",
        "MatchStatus"
    }

    required_records.update(
        PROBABILITY_MAPPING.values()
    )

    required_records.update(
        NUMERIC_MAPPING.values()
    )

    required_records.update(
        TEXT_MAPPING.values()
    )

    require(
        required_records.issubset(records.columns),
        "Invalid authoritative prediction schema."
    )

    records = records.set_index("MatchID")

    missing = set(ids) - set(records.index)

    require(
        not missing,
        f"Missing authoritative predictions: {sorted(missing)}"
    )

    records = records.loc[ids.tolist()].copy()

    records.index = output.index

    # Validate match identity.

    require(
        output["Home Team"].notna().all()
        and records["HomeTeam"].notna().all()
        and (
            output["Home Team"].astype(str)
            == records["HomeTeam"].astype(str)
        ).all(),
        "Home team mismatch."
    )

    require(
        output["Away Team"].notna().all()
        and records["AwayTeam"].notna().all()
        and (
            output["Away Team"].astype(str)
            == records["AwayTeam"].astype(str)
        ).all(),
        "Away team mismatch."
    )

    # Validate original prediction timestamps.

    prediction_times = records[
        "PredictionTimestampUTC"
    ].map(parse_utc)

    kickoff_times = records[
        "KickoffUTC"
    ].map(parse_utc)

    published_times = output[
        "PublishedUTC"
    ].map(parse_utc)

    require(
        (prediction_times < kickoff_times).all(),
        "Post-kickoff prediction detected."
    )

    require(
        (prediction_times <= published_times).all(),
        "Prediction timestamp exceeds publication time."
    )

    require(
        (published_times <= current_time).all(),
        "Future publication timestamp."
    )

    require(
        (kickoff_times > current_time).all(),
        "Expired fixture detected."
    )

    require(
        records["MatchStatus"].isin(
            ["TIMED", "SCHEDULED"]
        ).all(),
        "Non-upcoming fixture detected."
    )

    # Verify displayed kickoff against stored kickoff.

    def parse_ist(value):

        timestamp = pd.Timestamp(value)

        require(
            pd.notna(timestamp),
            "Missing dashboard kickoff."
        )

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(
                "Asia/Kolkata"
            )

        return timestamp.tz_convert("UTC")

    dashboard_kickoffs = output[
        "Kickoff IST"
    ].map(parse_ist)

    require(
        (
            dashboard_kickoffs.dt.floor("min")
            == kickoff_times.dt.floor("min")
        ).all(),
        "Dashboard kickoff mismatch."
    )

    # Stored probabilities must use the 0-1 scale.

    main_probabilities = records[
        [
            "HomeWinProbability",
            "DrawProbability",
            "AwayWinProbability"
        ]
    ].apply(
        pd.to_numeric,
        errors="raise"
    )

    require(
        np.isfinite(
            main_probabilities.to_numpy()
        ).all(),
        "Non-finite probabilities."
    )

    require(
        np.allclose(
            main_probabilities.sum(axis=1),
            1.0,
            atol=0.0001,
            rtol=0
        ),
        "Invalid probability normalization."
    )

    changes = []

    # Restore authoritative probability values.

    for target, source in PROBABILITY_MAPPING.items():

        values = pd.to_numeric(
            records[source],
            errors="raise"
        )

        require(
            np.isfinite(values.to_numpy()).all()
            and values.between(0, 1).all(),
            f"Invalid probability: {source}"
        )

        values = values.to_numpy(dtype=float) * 100

        previous = pd.to_numeric(
            output[target],
            errors="raise"
        ).to_numpy(dtype=float)

        changed = ~np.isclose(
            previous,
            values,
            atol=1e-6,
            rtol=0
        )

        changes.append({
            "field": target,
            "changed": int(changed.sum())
        })

        output[target] = values

    # Restore authoritative expected goals.

    for target, source in NUMERIC_MAPPING.items():

        values = pd.to_numeric(
            records[source],
            errors="raise"
        )

        require(
            np.isfinite(values.to_numpy()).all()
            and (values >= 0).all(),
            f"Invalid expected goals: {source}"
        )

        values = values.to_numpy(dtype=float)

        previous = pd.to_numeric(
            output[target],
            errors="raise"
        ).to_numpy(dtype=float)

        changed = ~np.isclose(
            previous,
            values,
            atol=1e-6,
            rtol=0
        )

        changes.append({
            "field": target,
            "changed": int(changed.sum())
        })

        output[target] = values

    # Restore authoritative prediction labels.

    for target, source in TEXT_MAPPING.items():

        require(
            records[source].notna().all(),
            f"Missing prediction value: {source}"
        )

        values = records[source].astype(str)

        changed = (
            output[target].astype(str) != values
        )

        changes.append({
            "field": target,
            "changed": int(changed.sum())
        })

        output[target] = values.to_numpy()

    for column in [
        "Standard Prediction",
        "Draw Sensitive Prediction"
    ]:

        require(
            output[column].isin(
                ["H", "D", "A"]
            ).all(),
            f"Invalid prediction label: {column}"
        )

    require(
        output["Most Likely Score"].str.fullmatch(
            r"\d+-\d+"
        ).all(),
        "Invalid scoreline."
    )

    require(
        output.shape == dashboard.shape,
        "Dashboard shape changed."
    )

    require(
        list(output.columns) == list(dashboard.columns),
        "Dashboard schema changed."
    )

    return {
        "dashboard": output,
        "matched_predictions": len(records),
        "reconciled_values": sum(
            item["changed"] for item in changes
        ),
        "changes": changes
    }


def reconcile_snapshot_v3(
    payload,
    authoritative_predictions,
    now=None
):

    snapshot = deepcopy(payload)

    require(
        isinstance(snapshot, dict),
        "Invalid snapshot payload."
    )

    required_fields = {
        "dashboard",
        "model_version",
        "season_start",
        "prediction_count",
        "published_at_utc",
        "snapshot_version"
    }

    require(
        required_fields.issubset(snapshot),
        "Missing snapshot fields."
    )

    table = snapshot["dashboard"]

    require(
        isinstance(table, dict)
        and {"schema", "data"}.issubset(table),
        "Unsupported dashboard serialization."
    )

    dashboard = pd.read_json(
        StringIO(json.dumps(table)),
        orient="table"
    )

    require(
        len(dashboard) == snapshot["prediction_count"],
        "Snapshot prediction count mismatch."
    )

    published_at = parse_utc(
        snapshot["published_at_utc"]
    )

    require(
        dashboard["PublishedUTC"].map(
            parse_utc
        ).eq(published_at).all(),
        "Snapshot publication timestamp mismatch."
    )

    result = reconcile_dashboard_v3(
        dashboard,
        authoritative_predictions,
        model_version=snapshot["model_version"],
        now=now
    )

    reconciled = result["dashboard"].copy()

    lookup = reconciled.set_index("MatchID")

    changed_fields = (
        set(PROBABILITY_MAPPING)
        | set(NUMERIC_MAPPING)
        | set(TEXT_MAPPING)
    )

    for row in table["data"]:

        match_id = int(row["MatchID"])

        for field in changed_fields:

            value = lookup.loc[match_id, field]

            if isinstance(value, np.generic):
                value = value.item()

            row[field] = value

    json.dumps(
        snapshot,
        allow_nan=False
    )

    reconstructed = pd.read_json(
        StringIO(json.dumps(snapshot["dashboard"])),
        orient="table"
    )

    pd.testing.assert_frame_equal(
        reconstructed.reset_index(drop=True),
        reconciled.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        atol=1e-8,
        rtol=0
    )

    return {
        "payload": snapshot,
        "dashboard": reconciled,
        "matched_predictions": result[
            "matched_predictions"
        ],
        "reconciled_values": result[
            "reconciled_values"
        ],
        "changes": result["changes"]
    }
