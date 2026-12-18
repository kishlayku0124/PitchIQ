import json
import math

from datetime import date, datetime, timezone
from numbers import Real

import cloud_store


HISTORY_TABLE = "historical_matches"

IDENTITY_FIELDS = (
    "season",
    "match_date",
    "home_team",
    "away_team",
)

REQUIRED_MATCH_FIELDS = (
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
    "Season",
)

RESULT_FIELDS = ("HTR", "FTR")


def validate_history_records(records):

    if not isinstance(records, list):
        raise TypeError("Records must be a list.")

    identities = set()
    validated = []

    for original in records:

        if not isinstance(original, dict):
            raise TypeError("Invalid historical record.")

        record = cloud_store.json_safe(original)

        if not set(IDENTITY_FIELDS).issubset(record):
            raise ValueError("Missing historical identity.")

        for key in IDENTITY_FIELDS:

            if not isinstance(record[key], str):
                raise ValueError("Invalid historical identity.")

            if not record[key].strip():
                raise ValueError("Empty historical identity.")

        match_date = date.fromisoformat(record["match_date"])

        if match_date > datetime.now(timezone.utc).date():
            raise ValueError("Future historical match.")

        if record["home_team"] == record["away_team"]:
            raise ValueError("Invalid team identity.")

        identity = tuple(
            record[key] for key in IDENTITY_FIELDS
        )

        if identity in identities:
            raise ValueError("Duplicate historical identity.")

        identities.add(identity)

        data = record.get("match_data")

        if not isinstance(data, dict):
            raise ValueError("Missing historical match data.")

        if not set(REQUIRED_MATCH_FIELDS).issubset(data):
            raise ValueError("Incomplete historical statistics.")

        for key in REQUIRED_MATCH_FIELDS:

            if data[key] is None:
                raise ValueError("Missing historical statistic.")

            if key in (
                "Date", "HomeTeam", "AwayTeam",
                "Season", "HTR", "FTR"
            ):
                continue

            value = data[key]

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value < 0
                or int(value) != value
            ):
                raise ValueError("Invalid historical statistic.")

        for key in RESULT_FIELDS:

            if data[key] not in ("H", "D", "A"):
                raise ValueError("Invalid match result.")

        def result_code(home, away):

            if home > away:
                return "H"

            if home < away:
                return "A"

            return "D"

        if data["FTR"] != result_code(
            data["FTHG"], data["FTAG"]
        ):
            raise ValueError("Full-time result mismatch.")

        if data["HTR"] != result_code(
            data["HTHG"], data["HTAG"]
        ):
            raise ValueError("Half-time result mismatch.")

        if (
            data["HTHG"] > data["FTHG"]
            or data["HTAG"] > data["FTAG"]
        ):
            raise ValueError("Invalid goal progression.")

        if str(data["Season"]) != record["season"]:
            raise ValueError("Season mismatch.")

        if data["HomeTeam"] != record["home_team"]:
            raise ValueError("Home team mismatch.")

        if data["AwayTeam"] != record["away_team"]:
            raise ValueError("Away team mismatch.")

        if date.fromisoformat(
            str(data["Date"])[:10]
        ) != match_date:
            raise ValueError("Match date mismatch.")

        clean_record = {
            key: record[key]
            for key in IDENTITY_FIELDS
        }

        clean_record["match_data"] = data

        json.dumps(
            clean_record,
            allow_nan=False
        )

        validated.append(clean_record)

    return validated


def execute_history_inserts_v3(
    records,
    *,
    dry_run=True,
    confirm_write=False,
):

    if type(dry_run) is not bool:
        raise TypeError("dry_run must be boolean.")

    if type(confirm_write) is not bool:
        raise TypeError("confirm_write must be boolean.")

    validated = validate_history_records(records)

    if dry_run:

        return {
            "success": True,
            "dry_run": True,
            "planned": len(validated),
            "submitted": 0,
        }

    if confirm_write is not True:
        raise PermissionError(
            "Explicit write confirmation required."
        )

    if not validated:

        return {
            "success": True,
            "dry_run": False,
            "planned": 0,
            "submitted": 0,
        }

    # Submit a single batch to avoid partial batch commits.
    if len(validated) > 250:
        raise ValueError(
            "Maximum 250 records per execution."
        )

    result = cloud_store.insert_cloud_records(
        HISTORY_TABLE,
        validated,
        batch_size=250,
        confirm_write=True,
    )

    if result.get("submitted") != len(validated):
        raise RuntimeError(
            "Unexpected cloud submission count."
        )

    return {
        "success": True,
        "dry_run": False,
        "planned": len(validated),
        "submitted": result["submitted"],
    }
