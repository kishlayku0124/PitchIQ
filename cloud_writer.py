
import math
import pandas as pd

from cloud_store import json_safe


RESULT_FIELDS = (
    "ActualHomeGoals",
    "ActualAwayGoals",
    "ActualResult",
    "StandardCorrect",
    "DrawSensitiveCorrect",
    "MatchStatus",
    "ResultUpdatedUTC"
)

PROTECTED_FIELDS = (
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
    "BTTSProbability"
)

PREDICTION_COLUMNS = PROTECTED_FIELDS + RESULT_FIELDS


def normalize_timestamp(value):

    timestamp = pd.to_datetime(
        value,
        utc=True,
        format="mixed",
        errors="raise"
    )

    if pd.isna(timestamp):
        raise ValueError("Missing timestamp")

    return timestamp


def prediction_identity(record):

    match_id = int(record["MatchID"])
    version = str(record["ModelVersion"]).strip()

    if match_id <= 0 or not version:
        raise ValueError("Invalid prediction identity")

    return match_id, version


def values_equal(left, right, field=None):

    # PITCHIQ_MODEL_VERSION_COMPATIBILITY
    # Compare model versions as identifiers, not floats.
    if field == "ModelVersion":
        if pd.isna(left) or pd.isna(right):
            return False

        return str(left).strip() == str(right).strip()

    if pd.isna(left) and pd.isna(right):
        return True

    if pd.isna(left) or pd.isna(right):
        return False

    if field in (
        "KickoffUTC",
        "PredictionTimestampUTC",
        "ResultUpdatedUTC"
    ):
        return (
            normalize_timestamp(left)
            == normalize_timestamp(right)
        )

    return bool(left == right)


def validate_schema(frame):

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected pandas DataFrame")

    if set(frame.columns) != set(PREDICTION_COLUMNS):
        raise ValueError("Invalid prediction schema")

    if frame.columns.duplicated().any():
        raise ValueError("Duplicate prediction columns")

    if frame[list(PROTECTED_FIELDS)].isna().any().any():
        raise ValueError("Missing protected fields")

    identities = [
        prediction_identity(record)
        for record in frame.to_dict("records")
    ]

    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate prediction identities")

    return True


def validate_new_prediction(record, now):

    kickoff = normalize_timestamp(record["KickoffUTC"])

    recorded = normalize_timestamp(
        record["PredictionTimestampUTC"]
    )

    if recorded >= kickoff or now >= kickoff:
        raise ValueError("Post-kickoff prediction rejected")

    if recorded > now:
        raise ValueError("Future prediction timestamp")

    if record["MatchStatus"] not in ("TIMED", "SCHEDULED"):
        raise ValueError("New prediction is not upcoming")

    for field in RESULT_FIELDS:

        if field != "MatchStatus":
            if not pd.isna(record[field]):
                raise ValueError("New prediction contains results")

    probabilities = [
        float(record["HomeWinProbability"]),
        float(record["DrawProbability"]),
        float(record["AwayWinProbability"])
    ]

    if not all(math.isfinite(p) for p in probabilities):
        raise ValueError("Non-finite probability")

    total = sum(probabilities)

    valid_fraction = (
        all(0 <= p <= 1 for p in probabilities)
        and math.isclose(total, 1, abs_tol=0.002)
    )

    valid_percentage = (
        all(0 <= p <= 100 for p in probabilities)
        and math.isclose(total, 100, abs_tol=0.2)
    )

    if not (valid_fraction or valid_percentage):
        raise ValueError("Invalid outcome probabilities")

    return True


def build_prediction_payload(record):

    match_id, version = prediction_identity(record)

    return {
        "match_id": match_id,
        "model_version": version,
        "season": str(record["Season"]),
        "kickoff_utc": normalize_timestamp(
            record["KickoffUTC"]
        ).isoformat(),
        "prediction_timestamp_utc": normalize_timestamp(
            record["PredictionTimestampUTC"]
        ).isoformat(),
        "prediction_data": json_safe(record)
    }


def plan_prediction_writes_v3(
    existing,
    incoming,
    now=None
):

    validate_schema(existing)
    validate_schema(incoming)

    now = (
        pd.Timestamp.now(tz="UTC")
        if now is None
        else normalize_timestamp(now)
    )

    existing_lookup = {
        prediction_identity(record): record
        for record in existing.to_dict("records")
    }

    inserts = []
    updates = []
    unchanged = 0

    for candidate in incoming.to_dict("records"):

        identity = prediction_identity(candidate)

        original = existing_lookup.get(identity)

        if original is None:

            validate_new_prediction(candidate, now)

            inserts.append(
                build_prediction_payload(candidate)
            )

            continue

        # Existing predictions are immutable.
        for field in PROTECTED_FIELDS:

            if not values_equal(
                original[field],
                candidate[field],
                field
            ):
                raise ValueError(
                    f"Protected field changed: {field}"
                )

        changed_results = {}

        for field in RESULT_FIELDS:

            if not values_equal(
                original[field],
                candidate[field],
                field
            ):
                changed_results[field] = json_safe(
                    candidate[field]
                )

        if not changed_results:
            unchanged += 1
            continue

        # Only prepare changes here.
        # Actual result validation and synchronization
        # remain the responsibility of the data engine.

        merged = original.copy()
        merged.update(changed_results)

        updates.append({
            "match_id": identity[0],
            "model_version": identity[1],
            "changes": changed_results,
            "prediction_data": json_safe(merged),
            "original_prediction_data": json_safe(original)
        })

    return {
        "inserts": inserts,
        "updates": updates,
        "unchanged": unchanged,
        "insert_count": len(inserts),
        "update_count": len(updates)
    }
