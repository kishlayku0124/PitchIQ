"""Football Match Predictor V3 Data Engine."""


import os
import time
import shutil
import tempfile

import numpy as np
import pandas as pd
import requests

from pathlib import Path
from io import StringIO
from datetime import datetime, timezone


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent


BACKUP_DIR_V3 = PROJECT_ROOT / 'data/backups'


HISTORY_FILE_V3 = PROJECT_ROOT / 'data/processed/historical_matches_v3.csv'


PREDICTION_DIR_V3 = PROJECT_ROOT / 'data/predictions'


PREDICTION_FILE_V3 = PROJECT_ROOT / 'data/predictions/prediction_history_v3.csv'


API_BASE_URL = 'https://api.football-data.org/v4'


PREDICTION_COLUMNS_V3 = ['MatchID',
 'Season',
 'Matchday',
 'KickoffUTC',
 'PredictionTimestampUTC',
 'ModelVersion',
 'HomeTeam',
 'AwayTeam',
 'HomeWinProbability',
 'DrawProbability',
 'AwayWinProbability',
 'StandardPrediction',
 'DrawSensitivePrediction',
 'Confidence',
 'SelectedConfidence',
 'ExpectedHomeGoals',
 'ExpectedAwayGoals',
 'MostLikelyScore',
 'Over25Probability',
 'BTTSProbability',
 'ActualHomeGoals',
 'ActualAwayGoals',
 'ActualResult',
 'StandardCorrect',
 'DrawSensitiveCorrect',
 'MatchStatus',
 'ResultUpdatedUTC']


team_mapping_v3 = {'Arsenal FC': 'Arsenal',
 'Aston Villa FC': 'Aston Villa',
 'AFC Bournemouth': 'Bournemouth',
 'Brentford FC': 'Brentford',
 'Brighton & Hove Albion FC': 'Brighton',
 'Chelsea FC': 'Chelsea',
 'Coventry City FC': 'Coventry',
 'Crystal Palace FC': 'Crystal Palace',
 'Everton FC': 'Everton',
 'Fulham FC': 'Fulham',
 'Hull City AFC': 'Hull',
 'Hull City FC': 'Hull',
 'Ipswich Town FC': 'Ipswich',
 'Leeds United FC': 'Leeds',
 'Liverpool FC': 'Liverpool',
 'Manchester City FC': 'Man City',
 'Manchester United FC': 'Man United',
 'Newcastle United FC': 'Newcastle',
 'Nottingham Forest FC': "Nott'm Forest",
 'Sunderland AFC': 'Sunderland',
 'Tottenham Hotspur FC': 'Tottenham'}


# ==========================================
# SECURE API CONFIGURATION
# ==========================================

API_HEADERS = {}

def configure_api_v3(api_key=None):

    token = api_key or os.getenv(
        "FOOTBALL_DATA_API_KEY"
    )

    if not token or not token.strip():
        raise RuntimeError(
            "Football Data API key is not configured."
        )

    API_HEADERS.clear()

    API_HEADERS["X-Auth-Token"] = token.strip()


_environment_token = os.getenv(
    "FOOTBALL_DATA_API_KEY"
)

if _environment_token:
    configure_api_v3(_environment_token)

del _environment_token


# ==========================================
# RUNTIME HISTORICAL DATA
# ==========================================

live_history = None


def configure_history_v3(history=None):

    global live_history

    if history is None:

        if not HISTORY_FILE_V3.exists():
            raise FileNotFoundError(
                HISTORY_FILE_V3
            )

        history = pd.read_csv(
            HISTORY_FILE_V3
        )

    history = history.copy()

    history["Date"] = pd.to_datetime(
        history["Date"],
        errors="raise"
    )

    live_history = history

    return live_history


if HISTORY_FILE_V3.exists():
    configure_history_v3()


def build_prediction_records_v3(
    dashboard,
    fixtures,
    prediction_timestamp=None
):

    dashboard = dashboard.copy()
    fixtures = fixtures.copy()

    # UTC recording timestamp
    now = pd.Timestamp.now(tz="UTC")

    if prediction_timestamp is None:
        timestamp = now
    else:
        timestamp = pd.Timestamp(prediction_timestamp)

        if timestamp.tzinfo is None:
            raise ValueError("Timestamp must include timezone.")

        timestamp = timestamp.tz_convert("UTC")

    if timestamp > now:
        raise ValueError("Future prediction timestamp detected.")

    # Validate unique fixture identities
    if dashboard["MatchID"].duplicated().any():
        raise ValueError("Duplicate prediction match IDs.")

    if fixtures["MatchID"].duplicated().any():
        raise ValueError("Duplicate fixture match IDs.")

    fixture_lookup = fixtures.set_index("MatchID")

    records = []
    skipped = []

    for _, row in dashboard.iterrows():

        match_id = row["MatchID"]

        if match_id not in fixture_lookup.index:
            raise ValueError(
                f"Fixture not found: {match_id}"
            )

        fixture = fixture_lookup.loc[match_id]

        kickoff = pd.to_datetime(
            fixture["KickoffUTC"],
            utc=True
        )

        # Reject invalid kickoff timestamps
        if pd.isna(kickoff):
            raise ValueError("Missing kickoff timestamp.")

        # Only record predictions before kickoff
        if (
            now >= kickoff
            or timestamp >= kickoff
            or fixture["Status"] not in ["TIMED", "SCHEDULED"]
        ):
            skipped.append(match_id)
            continue

        # Ensure fixture and prediction identities match
        if (
            row["Home Team"] != fixture["HomeTeam"]
            or row["Away Team"] != fixture["AwayTeam"]
        ):
            raise ValueError("Fixture team mismatch.")

        # Convert percentages into probabilities
        probabilities = {
            "H": float(row["Home Win (%)"]) / 100,
            "D": float(row["Draw (%)"]) / 100,
            "A": float(row["Away Win (%)"]) / 100
        }

        standard = row["Standard Prediction"]
        draw_sensitive = row["Draw Sensitive Prediction"]

        if standard not in probabilities:
            raise ValueError("Invalid standard prediction.")

        if draw_sensitive not in probabilities:
            raise ValueError("Invalid draw-sensitive prediction.")

        record = {
            "MatchID": int(match_id),
            "Season": fixture["Season"],
            "Matchday": int(fixture["Matchday"]),
            "KickoffUTC": kickoff.isoformat(),
            "PredictionTimestampUTC": timestamp.isoformat(),
            "ModelVersion": "3.0",

            "HomeTeam": row["Home Team"],
            "AwayTeam": row["Away Team"],

            "HomeWinProbability": probabilities["H"],
            "DrawProbability": probabilities["D"],
            "AwayWinProbability": probabilities["A"],

            "StandardPrediction": standard,
            "DrawSensitivePrediction": draw_sensitive,

            "Confidence": probabilities[standard],

            "SelectedConfidence": probabilities[
                draw_sensitive
            ],

            "ExpectedHomeGoals": float(
                row["Expected Home Goals"]
            ),

            "ExpectedAwayGoals": float(
                row["Expected Away Goals"]
            ),

            "MostLikelyScore": row["Most Likely Score"],

            "Over25Probability": float(
                row["Over 2.5 Goals (%)"]
            ) / 100,

            "BTTSProbability": float(
                row["BTTS (%)"]
            ) / 100,

            "ActualHomeGoals": np.nan,
            "ActualAwayGoals": np.nan,
            "ActualResult": None,

            "StandardCorrect": None,
            "DrawSensitiveCorrect": None,

            "MatchStatus": fixture["Status"],
            "ResultUpdatedUTC": None
        }

        records.append(record)

    records_df = pd.DataFrame(
        records,
        columns=PREDICTION_COLUMNS_V3
    )

    print("PREDICTION RECORD CONSTRUCTION")
    print("=" * 60)

    print("Input predictions:", len(dashboard))
    print("Records constructed:", len(records_df))
    print("Skipped fixtures:", len(skipped))
    print("Tracking columns:", len(records_df.columns))
    print("Recording timestamp:", timestamp)

    return records_df


def fetch_latest_data_v3(season_start=2026):

    start_time = time.time()

    season = (
        f"{season_start}/"
        f"{str(season_start + 1)[-2:]}"
    )

    season_code = (
        str(season_start)[-2:]
        + str(season_start + 1)[-2:]
    )

    print("FETCHING LATEST FOOTBALL DATA")
    print("=" * 60)
    print("Season:", season)

    # STEP 1: Fetch API fixtures

    response = requests.get(
        f"{API_BASE_URL}/competitions/PL/matches",
        headers=API_HEADERS,
        params={"season": season_start},
        timeout=30
    )

    response.raise_for_status()

    api_matches = response.json()["matches"]

    if not api_matches:
        raise ValueError("API returned no fixtures.")

    print("\nAPI connection: SUCCESS")
    print("API fixtures:", len(api_matches))

    # STEP 2: Download detailed statistics

    csv_url = (
        "https://www.football-data.co.uk/"
        f"mmz4281/{season_code}/E0.csv"
    )

    csv_response = requests.get(
        csv_url,
        timeout=30
    )

    csv_response.raise_for_status()

    raw_data = pd.read_csv(
        StringIO(csv_response.text)
    )

    if raw_data.empty:
        raise ValueError("Downloaded dataset is empty.")

    required_columns = {
        "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR"
    }

    if not required_columns.issubset(raw_data.columns):
        raise ValueError("Downloaded dataset schema invalid.")

    print("\nCSV download: SUCCESS")
    print("Downloaded rows:", len(raw_data))
    print("Downloaded columns:", len(raw_data.columns))

    print(
        "\nExecution time:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("\nALL DATA SOURCES FETCHED SUCCESSFULLY!")

    return api_matches, raw_data


def load_history_v3():

    if not HISTORY_FILE_V3.exists():
        raise FileNotFoundError(
            "Historical database not found."
        )

    history = pd.read_csv(
        HISTORY_FILE_V3,
        parse_dates=["Date"]
    )

    if list(history.columns) != list(live_history.columns):
        raise ValueError("Database schema mismatch.")

    if history.empty:
        raise ValueError("Empty database.")

    if history.isna().any().any():
        raise ValueError("Missing database values.")

    if history.duplicated(
        subset=["Season", "HomeTeam", "AwayTeam"]
    ).any():
        raise ValueError("Duplicate matches detected.")

    return history


def load_prediction_history_v3():

    if not PREDICTION_FILE_V3.exists():

        return pd.DataFrame(
            columns=PREDICTION_COLUMNS_V3
        )

    history = pd.read_csv(
        PREDICTION_FILE_V3,
        dtype={
            "MatchID": "Int64",
            "Season": "string",
            "ModelVersion": "string",
            "MostLikelyScore": "string"
        }
    )

    # Validate database schema

    if list(history.columns) != PREDICTION_COLUMNS_V3:

        raise ValueError(
            "Prediction history schema mismatch."
        )

    # Validate match IDs

    if history["MatchID"].isna().any():

        raise ValueError(
            "Missing match IDs detected."
        )

    # Prevent duplicate predictions

    if history["MatchID"].duplicated().any():

        raise ValueError(
            "Duplicate prediction records detected."
        )

    # Restore timestamp columns

    timestamp_columns = [
        "KickoffUTC",
        "PredictionTimestampUTC",
        "ResultUpdatedUTC"
    ]

    for column in timestamp_columns:

        history[column] = pd.to_datetime(
            history[column],
            format="ISO8601",
            utc=True,
            errors="raise"
        )

    # Validate required timestamps

    required_timestamps = [
        "KickoffUTC",
        "PredictionTimestampUTC"
    ]

    if history[required_timestamps].isna().any().any():

        raise ValueError(
            "Missing required prediction timestamps."
        )

    # Reject post-kickoff prediction records

    if (
        history["PredictionTimestampUTC"]
        >= history["KickoffUTC"]
    ).any():

        raise ValueError(
            "Post-kickoff prediction records detected."
        )

    return history


def normalize_prediction_storage_v3(df):

    return pd.read_csv(
        StringIO(df.to_csv(index=False)),
        float_precision="round_trip"
    )


def persist_prediction_results_v3(api_data):

    # Load original prediction database
    original = load_prediction_history_v3()

    # Synchronize actual results
    updated, sync_report = (
        synchronize_prediction_results_v3(
            prediction_history=original.copy(deep=True),
            api_data=api_data
        )
    )

    # ======================================
    # VALIDATION
    # ======================================

    assert list(updated.columns) == list(
        PREDICTION_COLUMNS_V3
    )

    assert len(original) == len(updated)

    assert not updated["MatchID"].duplicated().any()

    # Only these columns may change
    mutable_columns = [
        "ActualHomeGoals",
        "ActualAwayGoals",
        "ActualResult",
        "StandardCorrect",
        "DrawSensitiveCorrect",
        "MatchStatus",
        "ResultUpdatedUTC"
    ]

    immutable_columns = [
        col for col in PREDICTION_COLUMNS_V3
        if col not in mutable_columns
    ]

    original_normalized = (
        normalize_prediction_storage_v3(original)
    )

    updated_normalized = (
        normalize_prediction_storage_v3(updated)
    )

    # Protect original predictions
    pd.testing.assert_frame_equal(
        original_normalized[immutable_columns],
        updated_normalized[immutable_columns],
        check_dtype=False,
        check_exact=True
    )

    # Detect whether anything actually changed
    database_changed = not (
        original_normalized.equals(updated_normalized)
    )

    backup_path = None
    database_saved = False

    # ======================================
    # SAFE DATABASE WRITE
    # ======================================

    if database_changed:

        backup_dir = PREDICTION_DIR_V3 / "backups"

        backup_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        backup_path = backup_dir / (
            f"prediction_backup_{timestamp}.csv"
        )

        temp_path = None

        try:

            # Write updated data to temporary file
            with tempfile.NamedTemporaryFile(
                dir=PREDICTION_DIR_V3,
                suffix=".csv",
                delete=False
            ) as temp:

                temp_path = Path(temp.name)

            updated.to_csv(
                temp_path,
                index=False
            )

            # Validate temporary database
            verification = pd.read_csv(
                temp_path,
                float_precision="round_trip"
            )

            pd.testing.assert_frame_equal(
                updated_normalized,
                verification,
                check_dtype=False,
                check_exact=True
            )

            # Backup existing database
            shutil.copy2(
                PREDICTION_FILE_V3,
                backup_path
            )

            # Atomically replace database
            os.replace(
                temp_path,
                PREDICTION_FILE_V3
            )

            database_saved = True

        finally:

            if (
                temp_path is not None
                and temp_path.exists()
            ):
                temp_path.unlink()

    # ======================================
    # FINAL REPORT
    # ======================================

    report = {
        **sync_report,
        "Original Predictions Preserved": True,
        "Database Changed": database_changed,
        "Database Saved": database_saved,
        "Backup": (
            str(backup_path)
            if backup_path is not None
            else None
        ),
        "Persistence Successful": True
    }

    return updated, report


def process_api_fixtures_v3(api_matches, season_start=2026):

    season = f"{season_start}/{str(season_start + 1)[-2:]}"

    records = []

    for match in api_matches:

        kickoff_utc = pd.to_datetime(
            match["utcDate"],
            utc=True
        )

        kickoff_ist = kickoff_utc.tz_convert(
            "Asia/Kolkata"
        )

        api_home = match["homeTeam"]["name"]
        api_away = match["awayTeam"]["name"]

        if api_home not in team_mapping_v3:
            raise ValueError(
                f"Unmapped home team: {api_home}"
            )

        if api_away not in team_mapping_v3:
            raise ValueError(
                f"Unmapped away team: {api_away}"
            )

        records.append({
            "MatchID": match["id"],
            "Date": kickoff_utc.tz_localize(None).normalize(),
            "Matchday": match["matchday"],
            "Status": match["status"],
            "APIHomeTeam": api_home,
            "APIAwayTeam": api_away,

            "HomeGoals": match["score"]["fullTime"]["home"],
            "AwayGoals": match["score"]["fullTime"]["away"],

            "KickoffUTC": kickoff_utc,
            "KickoffIST": kickoff_ist,

            "HomeTeam": team_mapping_v3[api_home],
            "AwayTeam": team_mapping_v3[api_away],

            "Season": season
        })

    fixtures = pd.DataFrame(records)

    fixtures = fixtures.sort_values(
        "KickoffUTC"
    ).reset_index(drop=True)

    if fixtures.empty:
        raise ValueError("No fixtures processed.")

    if fixtures["MatchID"].duplicated().any():
        raise ValueError("Duplicate API match IDs.")

    if fixtures[["HomeTeam", "AwayTeam"]].isna().any().any():
        raise ValueError("Missing team mappings.")

    return fixtures


def process_latest_csv_v3(raw_data, season_start=2026):

    season = f"{season_start}/{str(season_start + 1)[-2:]}"

    data = raw_data.copy()

    # Remove encoding artifacts from column names
    data.columns = (
        data.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.replace("ï»¿", "", regex=False)
        .str.strip()
    )

    required_columns = [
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

    data["Season"] = season

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing historical columns: {missing_columns}"
        )

    # Retain completed matches only
    data = data[
        data["FTR"].isin(["H", "D", "A"])
    ].copy()

    data["Date"] = pd.to_datetime(
        data["Date"],
        dayfirst=True,
        errors="raise"
    ).dt.normalize()

    numeric_columns = [
        "HTHG", "HTAG",
        "FTHG", "FTAG",
        "HS", "AS",
        "HST", "AST",
        "HC", "AC",
        "HY", "AY"
    ]

    for col in numeric_columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="raise"
        ).astype(float)

    data = data[required_columns]

    if data.empty:
        raise ValueError("No completed matches available.")

    if data.isna().any().any():
        raise ValueError("Downloaded statistics contain missing values.")

    if data.duplicated(
        subset=["Season", "HomeTeam", "AwayTeam"]
    ).any():
        raise ValueError("Duplicate completed matches.")

    data = data.sort_values(
        ["Date", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)

    return data


def refresh_database_v3(season_start=2026, *, history_override=None, persist_history=True):

    if type(persist_history) is not bool:
        raise TypeError("persist_history must be boolean.")
    if history_override is not None and persist_history:
        raise ValueError("External history cannot be saved into the local database.")

    start_time = time.time()

    season = f"{season_start}/{str(season_start + 1)[-2:]}"

    print("V3 AUTOMATIC DATABASE REFRESH")
    print("=" * 60)

    # STEP 1: Load existing historical database

    if history_override is None:
        history = load_history_v3()
    else:
        required = [
            "Date", "HomeTeam", "AwayTeam", "HTHG", "HTAG", "HTR",
            "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST",
            "HC", "AC", "HY", "AY", "Season"
        ]
        if not isinstance(history_override, pd.DataFrame):
            raise TypeError("External history must be a DataFrame.")
        if list(history_override.columns) != required:
            raise ValueError("External history schema mismatch.")
        history = history_override.copy(deep=True)
        history["Date"] = pd.to_datetime(history["Date"], errors="raise")
        if history.empty or history.isna().any().any():
            raise ValueError("Incomplete external history.")
        if history.duplicated(["Season", "HomeTeam", "AwayTeam"]).any():
            raise ValueError("Duplicate external historical matches.")

    print("\n[1/5] Historical database loaded")
    print("Existing matches:", len(history))

    # STEP 2: Fetch latest data

    raw_api, raw_csv = fetch_latest_data_v3(
        season_start=season_start
    )

    print("\n[2/5] Latest data fetched")

    # STEP 3: Process downloaded data

    fixtures = process_api_fixtures_v3(
        raw_api,
        season_start
    )

    latest_data = process_latest_csv_v3(
        raw_csv,
        season_start
    )

    completed_api = fixtures[
        fixtures["Status"] == "FINISHED"
    ].copy()

    # Select strictly upcoming fixtures

    current_utc = pd.Timestamp.now(tz="UTC")

    kickoff_utc = pd.to_datetime(
        fixtures["KickoffUTC"],
        format="mixed",
        utc=True,
        errors="raise"
    )

    upcoming = fixtures[
        fixtures["Status"].isin(
            ["TIMED", "SCHEDULED"]
        )
        & (kickoff_utc > current_utc)
    ].copy()
    print("\n[3/5] Downloaded data processed")

    # STEP 4: Synchronize available historical statistics

    match_keys = ["Date", "HomeTeam", "AwayTeam"]

    csv_keys = latest_data[match_keys].copy()

    assert not csv_keys.duplicated().any()
    assert not completed_api.duplicated(match_keys).any()

    # Separate API matches with available CSV statistics
    api_comparison = completed_api.merge(
        csv_keys,
        on=match_keys,
        how="left",
        indicator=True,
        validate="one_to_one"
    )

    verified_api = api_comparison[
        api_comparison["_merge"] == "both"
    ].drop(columns="_merge").copy()

    pending_statistics = api_comparison[
        api_comparison["_merge"] == "left_only"
    ].drop(columns="_merge").copy()

    print("\nDATA SOURCE AVAILABILITY")
    print("=" * 60)

    print("Completed API matches:", len(completed_api))
    print("Completed CSV matches:", len(latest_data))
    print("Matched records:", len(verified_api))
    print("Pending CSV statistics:", len(pending_statistics))

    if not pending_statistics.empty:
        print("\nWARNING: Historical statistics are pending.")

        print(
            pending_statistics[
                [
                    "Date",
                    "HomeTeam",
                    "AwayTeam",
                    "HomeGoals",
                    "AwayGoals"
                ]
            ].to_string(index=False)
        )

    # Never silently ignore unmatched CSV records
    # Identify CSV matches awaiting API verification.
    csv_comparison = latest_data.merge(
        verified_api[match_keys],
        on=match_keys,
        how="left",
        indicator=True,
        validate="one_to_one"
    )

    pending_api_verification = csv_comparison.loc[
        csv_comparison["_merge"].eq("left_only")
    ].drop(columns="_merge").copy()

    if not pending_api_verification.empty:

        # Confirm that each unmatched CSV match corresponds
        # to a known fixture in the full API schedule.

        identity_keys = ["Season", "HomeTeam", "AwayTeam"]

        api_schedule = fixtures[
            identity_keys + ["Date", "Status", "KickoffUTC"]
        ].copy()

        pending_check = pending_api_verification.merge(
            api_schedule,
            on=identity_keys,
            how="left",
            suffixes=("_CSV", "_API"),
            indicator=True,
            validate="one_to_one"
        )

        if not pending_check["_merge"].eq("both").all():
            raise ValueError(
                "Unmatched CSV records have unknown fixture identities."
            )

        if not pending_check["Date_CSV"].eq(
            pending_check["Date_API"]
        ).all():
            raise ValueError(
                "Cross-source fixture date mismatch detected."
            )

        if not pending_check["Status"].isin([
            "TIMED",
            "SCHEDULED",
            "IN_PLAY",
            "PAUSED"
        ]).all():
            raise ValueError(
                "Unexpected API status for unmatched CSV records."
            )

        pending_kickoff = pd.to_datetime(
            pending_check["KickoffUTC"],
            utc=True,
            errors="raise"
        )

        if not (
            pending_kickoff < pd.Timestamp.now(tz="UTC")
        ).all():
            raise ValueError(
                "CSV contains results for future fixtures."
            )

        print("\nWARNING: CSV results awaiting API verification.")

        print(
            pending_check[
                [
                    "Date_CSV",
                    "HomeTeam",
                    "AwayTeam",
                    "FTHG",
                    "FTAG",
                    "Status"
                ]
            ].to_string(index=False)
        )

    # Only pass jointly matched records to the original
    # strict synchronization function.

    latest_data = csv_comparison.loc[
        csv_comparison["_merge"].eq("both")
    ].drop(columns="_merge").copy()

    if latest_data.empty:
        raise ValueError(
            "No jointly verified historical matches available."
        )

    print(
        "Pending API verification:",
        len(pending_api_verification)
    )

    # Preserve original synchronization and validation
    updated_history, sync_report = synchronize_history_v3(
        history=history,
        latest_data=latest_data,
        api_data=verified_api,
        season=season
    )

    sync_report["Pending CSV Statistics"] = len(
        pending_statistics
    )

    sync_report["Pending API Verification"] = len(
        pending_api_verification
    )

    sync_report["Data Sources Fully Synchronized"] = (
        len(pending_statistics) == 0
        and len(pending_api_verification) == 0
    )

    sync_report["Pending API Fixtures"] = (
        pending_api_verification[
            ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
        ].to_dict("records")
    )

    print("\n[4/5] Database synchronization completed")

    # STEP 5: Save only when changes exist

    changes_detected = (
        sync_report["New Matches Added"] > 0
        or sync_report["Historical Corrections"] > 0
    )

    save_report = None

    if changes_detected and persist_history:

        save_report = save_history_v3(
            updated_history
        )

        print("\n[5/5] Updated database saved")

    elif not persist_history:
        print("\n[5/5] In-memory history ready")
        print("Local database write disabled")

    else:

        print("\n[5/5] No changes detected")
        print("Database write skipped")

    # Final validation: cloud mode does not reload the local database.

    saved_history = load_history_v3() if persist_history else updated_history.copy(deep=True)

    pd.testing.assert_frame_equal(
        updated_history.reset_index(drop=True),
        saved_history.reset_index(drop=True),
        check_dtype=False
    )

    report = {
        "Season": season,
        "Previous Matches": len(history),
        "Updated Matches": len(updated_history),
        "New Matches Added": sync_report["New Matches Added"],
        "Historical Corrections": sync_report["Historical Corrections"],
        "Completed Fixtures": len(completed_api),
        "Upcoming Fixtures": len(upcoming),
        "Latest Match Date": updated_history["Date"].max(),
        "Database Changed": changes_detected,
        "Database Saved": (
            bool(save_report["Saved"])
            if save_report is not None
            else False
        ),
        "Execution Time (s)": round(
            time.time() - start_time, 2
        ),
        "Refresh Successful": True
    }

    return {
        "history": saved_history,
        "fixtures": fixtures,
        "completed": completed_api,
        "upcoming": upcoming,
        "sync_report": sync_report,
        "save_report": save_report,
        "report": report
    }


def save_history_v3(history):

    history = history.copy()

    keys = ["Season", "HomeTeam", "AwayTeam"]

    required_columns = list(live_history.columns)

    if list(history.columns) != required_columns:
        raise ValueError("Database schema mismatch.")

    if history.empty:
        raise ValueError("Empty database.")

    if history.isna().any().any():
        raise ValueError("Database contains missing values.")

    if history.duplicated(subset=keys).any():
        raise ValueError("Duplicate matches detected.")

    history["Date"] = pd.to_datetime(history["Date"])

    history = history.sort_values(
        ["Date", "HomeTeam", "AwayTeam"]
    ).reset_index(drop=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    temp_file = HISTORY_FILE_V3.with_suffix(".tmp")

    backup_file = None

    try:

        history.to_csv(temp_file, index=False)

        verification = pd.read_csv(
            temp_file,
            parse_dates=["Date"]
        )

        pd.testing.assert_frame_equal(
            history,
            verification,
            check_dtype=False
        )

        if HISTORY_FILE_V3.exists():

            backup_file = BACKUP_DIR_V3 / (
                f"history_backup_{timestamp}.csv"
            )

            shutil.copy2(
                HISTORY_FILE_V3,
                backup_file
            )

        os.replace(temp_file, HISTORY_FILE_V3)

    finally:

        if temp_file.exists():
            temp_file.unlink()

    return {
        "Saved": True,
        "Total Matches": len(history),
        "Columns": len(history.columns),
        "Latest Date": history["Date"].max(),
        "File": str(HISTORY_FILE_V3),
        "Backup": str(backup_file) if backup_file else None
    }


def save_predictions_v3(new_records):

    new_records = new_records.copy()

    required_columns = list(PREDICTION_COLUMNS_V3)

    # Validate incoming schema
    if list(new_records.columns) != required_columns:
        raise ValueError("Prediction schema mismatch.")

    if new_records["MatchID"].isna().any():
        raise ValueError("Missing match IDs.")

    if new_records["MatchID"].duplicated().any():
        raise ValueError("Duplicate incoming match IDs.")

    # Load existing prediction history
    if PREDICTION_FILE_V3.exists():

        existing = pd.read_csv(
            PREDICTION_FILE_V3,
            dtype={"ModelVersion": str}
        )

    else:

        existing = pd.DataFrame(
            columns=required_columns
        )

    if list(existing.columns) != required_columns:
        raise ValueError("Existing history schema mismatch.")

    if existing["MatchID"].isna().any():
        raise ValueError("Missing existing match IDs.")

    if existing["MatchID"].duplicated().any():
        raise ValueError("Existing history has duplicates.")

    previous_total = len(existing)

    # Preserve original predictions
    existing_ids = set(
        existing["MatchID"].astype(int)
    )

    incoming_ids = new_records["MatchID"].astype(int)

    fresh_records = new_records[
        ~incoming_ids.isin(existing_ids)
    ].copy()

    skipped_duplicates = (
        len(new_records) - len(fresh_records)
    )

    # Nothing new to save
    if fresh_records.empty:

        return existing, {
            "Previous Predictions": previous_total,
            "New Predictions Added": 0,
            "Existing Predictions Preserved": previous_total,
            "Duplicates Skipped": skipped_duplicates,
            "Total Predictions": previous_total,
            "Database Saved": False,
            "Backup": None
        }

    # Validate new probabilities
    probability_columns = [
        "HomeWinProbability",
        "DrawProbability",
        "AwayWinProbability"
    ]

    probs = fresh_records[
        probability_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(probs).all():
        raise ValueError("Invalid probability values.")

    if not ((probs >= 0) & (probs <= 1)).all():
        raise ValueError("Probability out of range.")

    if not np.allclose(
        probs.sum(axis=1),
        1,
        atol=0.0002
    ):
        raise ValueError("Probability sums are invalid.")

    # Validate original prediction timestamps
    prediction_times = pd.to_datetime(
        fresh_records["PredictionTimestampUTC"],
        utc=True
    )

    kickoff_times = pd.to_datetime(
        fresh_records["KickoffUTC"],
        utc=True
    )

    now = pd.Timestamp.now(tz="UTC")

    if not (
        (prediction_times < kickoff_times)
        & (prediction_times <= now)
    ).all():
        raise ValueError("Invalid prediction timestamps.")

    # Reject already populated actual results
    result_columns = [
        "ActualHomeGoals",
        "ActualAwayGoals",
        "ActualResult",
        "StandardCorrect",
        "DrawSensitiveCorrect",
        "ResultUpdatedUTC"
    ]

    if fresh_records[result_columns].notna().any().any():
        raise ValueError("New records contain actual results.")

    # Append without modifying existing predictions
    if existing.empty:

        updated = fresh_records.copy()

    else:

        updated = pd.concat(
            [existing, fresh_records],
            ignore_index=True
        )

    if updated["MatchID"].duplicated().any():
        raise ValueError("Duplicate match IDs after merging.")

    updated = updated.reset_index(drop=True)

    # Prepare storage
    PREDICTION_FILE_V3.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_backup_dir = (
        PREDICTION_FILE_V3.parent / "backups"
    )

    prediction_backup_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    backup_path = None

    # Backup existing prediction history
    if PREDICTION_FILE_V3.exists():

        stamp = pd.Timestamp.now(
            tz="UTC"
        ).strftime("%Y%m%d_%H%M%S_%f")

        backup_path = (
            prediction_backup_dir
            / f"prediction_backup_{stamp}.csv"
        )

        shutil.copy2(
            PREDICTION_FILE_V3,
            backup_path
        )

    # Atomic file writing
    temp_file = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=PREDICTION_FILE_V3.parent,
            suffix=".tmp",
            delete=False
        ) as temporary:

            temp_file = Path(temporary.name)

        updated.to_csv(
            temp_file,
            index=False
        )

        # Validate temporary file before replacement
        verification = pd.read_csv(
            temp_file,
            dtype={"ModelVersion": str}
        )

        # Normalize missing values before verification
        expected_check = updated.astype(object)
        actual_check = verification.astype(object)

        expected_check = expected_check.where(
            pd.notna(expected_check), None
        )

        actual_check = actual_check.where(
            pd.notna(actual_check), None
        )

        # Validate CSV round-trip consistency
        pd.testing.assert_frame_equal(
            expected_check,
            actual_check,
            check_dtype=False
        )

        os.replace(
            temp_file,
            PREDICTION_FILE_V3
        )

    finally:

        if temp_file is not None and temp_file.exists():
            temp_file.unlink()

    report = {
        "Previous Predictions": previous_total,
        "New Predictions Added": len(fresh_records),
        "Existing Predictions Preserved": previous_total,
        "Duplicates Skipped": skipped_duplicates,
        "Total Predictions": len(updated),
        "Database Saved": True,
        "Backup": str(backup_path) if backup_path else None
    }

    return updated, report


def synchronize_history_v3(history, latest_data, api_data, season):

    keys = ["Season", "HomeTeam", "AwayTeam"]

    history = history.copy()
    latest_data = latest_data.copy()
    api_data = api_data.copy()

    required_columns = list(history.columns)

    # Validate required columns
    missing = [
        col for col in required_columns
        if col not in latest_data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    latest_data = latest_data[required_columns].copy()

    # Normalize dates
    for frame in [history, latest_data, api_data]:

        frame["Date"] = pd.to_datetime(
            frame["Date"]
        ).dt.normalize()

    # Restrict update to selected season
    latest_data = latest_data[
        latest_data["Season"] == season
    ].copy()

    api_completed = api_data[
        (api_data["Status"] == "FINISHED") &
        (api_data["Season"] == season)
    ].copy()

    if latest_data.empty or api_completed.empty:
        raise ValueError("No completed matches available.")

    # Validate data integrity
    if latest_data.isna().any().any():
        raise ValueError("Downloaded data has missing values.")

    if history.duplicated(subset=keys).any():
        raise ValueError("Historical duplicates detected.")

    if latest_data.duplicated(subset=keys).any():
        raise ValueError("Downloaded duplicates detected.")

    # Cross-source validation
    verified = api_completed[
        keys + ["Date", "HomeGoals", "AwayGoals"]
    ].merge(
        latest_data[
            keys + ["Date", "FTHG", "FTAG"]
        ],
        on=keys,
        how="outer",
        suffixes=("_API", "_CSV"),
        indicator=True,
        validate="one_to_one"
    )

    if not verified["_merge"].eq("both").all():
        raise ValueError(
            "Data sources are not fully synchronized."
        )

    scores_valid = (
        verified["HomeGoals"].eq(verified["FTHG"]) &
        verified["AwayGoals"].eq(verified["FTAG"])
    ).all()

    dates_valid = verified["Date_API"].eq(
        verified["Date_CSV"]
    ).all()

    if not scores_valid or not dates_valid:
        raise ValueError("Cross-source mismatch detected.")

    # Validate full-time results
    expected_results = np.select(
        [
            latest_data["FTHG"] > latest_data["FTAG"],
            latest_data["FTHG"] < latest_data["FTAG"]
        ],
        ["H", "A"],
        default="D"
    )

    if not np.array_equal(
        expected_results,
        latest_data["FTR"].to_numpy()
    ):
        raise ValueError("Invalid full-time results.")

    # Separate previous and current seasons
    previous_history = history[
        history["Season"] != season
    ].copy()

    current_history = history[
        history["Season"] == season
    ].copy()

    old = current_history.set_index(keys)
    new = latest_data.set_index(keys)

    # Prevent accidental removal of existing matches
    removed_keys = old.index.difference(new.index)

    if len(removed_keys) > 0:
        raise ValueError(
            "Downloaded data is missing existing matches."
        )

    # Identify new matches
    new_keys = new.index.difference(old.index)

    # Identify corrected matches
    common_keys = old.index.intersection(new.index)

    changed = (
        old.loc[common_keys] != new.loc[common_keys]
    ).any(axis=1)

    corrections = int(changed.sum())

    # Build updated historical database
    updated_history = pd.concat(
        [previous_history, latest_data],
        ignore_index=True
    )

    updated_history = updated_history[
        required_columns
    ].sort_values(
        ["Date", "HomeTeam", "AwayTeam"],
        kind="stable"
    ).reset_index(drop=True)

    # Final integrity validation
    assert not updated_history.duplicated(
        subset=keys
    ).any()

    assert updated_history.isna().sum().sum() == 0

    assert len(updated_history) == (
        len(history) + len(new_keys)
    )

    report = {
        "Previous Total": len(history),
        "Updated Total": len(updated_history),
        "Verified Matches": len(verified),
        "New Matches Added": len(new_keys),
        "Historical Corrections": corrections,
        "Duplicate Matches": 0,
        "Missing Values": 0,
        "Latest Date": updated_history["Date"].max(),
        "Update Successful": True
    }

    return updated_history, report


def synchronize_prediction_results_v3(
    prediction_history,
    api_data
):

    history = prediction_history.copy()
    fixtures = api_data.copy()

    # ========================================
    # PROTECT COMPLETED RESULTS FROM STALE API
    # ========================================

    protected_results = history[
        history["MatchStatus"].eq("FINISHED")
        & history["ActualResult"].isin(["H", "D", "A"])
        & history["ActualHomeGoals"].notna()
        & history["ActualAwayGoals"].notna()
    ].set_index("MatchID")

    protected_count = 0

    for api_idx, api_row in fixtures.iterrows():

        match_id = api_row["MatchID"]

        if match_id not in protected_results.index:
            continue

        api_status = str(api_row["Status"]).upper()

        if (
            api_status != "FINISHED"
            or pd.isna(api_row["HomeGoals"])
            or pd.isna(api_row["AwayGoals"])
        ):

            stored_result = protected_results.loc[match_id]

            fixtures.at[api_idx, "Status"] = "FINISHED"

            fixtures.at[api_idx, "HomeGoals"] = (
                stored_result["ActualHomeGoals"]
            )

            fixtures.at[api_idx, "AwayGoals"] = (
                stored_result["ActualAwayGoals"]
            )

            protected_count += 1

    if protected_count > 0:
        print(
            "Previously completed results protected:",
            protected_count
        )

    history["ActualResult"] = (
        history["ActualResult"].astype(object)
    )

    history["ResultUpdatedUTC"] = (
        history["ResultUpdatedUTC"].astype(object)
    )

    history["MatchStatus"] = (
        history["MatchStatus"].astype(object)
    )

    required_columns = [
        "MatchID",
        "Status",
        "HomeGoals",
        "AwayGoals"
    ]

    missing = [
        col for col in required_columns
        if col not in fixtures.columns
    ]

    if missing:
        raise ValueError(
            f"Missing API columns: {missing}"
        )

    if history["MatchID"].duplicated().any():
        raise ValueError(
            "Duplicate prediction match IDs."
        )

    if fixtures["MatchID"].duplicated().any():
        raise ValueError(
            "Duplicate API match IDs."
        )

    fixtures = fixtures.set_index("MatchID")

    updated_matches = 0
    corrected_results = 0
    pending_matches = 0
    missing_matches = 0

    timestamp = pd.Timestamp.now(tz="UTC")

    def same_value(old, new):

        if pd.isna(old):
            return False

        return bool(old == new)

    for idx, row in history.iterrows():

        match_id = row["MatchID"]

        if match_id not in fixtures.index:

            missing_matches += 1
            continue

        fixture = fixtures.loc[match_id]

        status = fixture["Status"]

        history.at[idx, "MatchStatus"] = status

        if status != "FINISHED":

            pending_matches += 1
            continue

        home_goals = fixture["HomeGoals"]
        away_goals = fixture["AwayGoals"]

        if pd.isna(home_goals) or pd.isna(away_goals):

            raise ValueError(
                f"Missing final score: {match_id}"
            )

        if (
            home_goals < 0
            or away_goals < 0
            or home_goals % 1 != 0
            or away_goals % 1 != 0
        ):

            raise ValueError(
                f"Invalid final score: {match_id}"
            )

        home_goals = int(home_goals)
        away_goals = int(away_goals)

        if home_goals > away_goals:
            actual_result = "H"

        elif home_goals < away_goals:
            actual_result = "A"

        else:
            actual_result = "D"

        standard_correct = int(
            row["StandardPrediction"]
            == actual_result
        )

        draw_correct = int(
            row["DrawSensitivePrediction"]
            == actual_result
        )

        updates = {
            "ActualHomeGoals": home_goals,
            "ActualAwayGoals": away_goals,
            "ActualResult": actual_result,
            "StandardCorrect": standard_correct,
            "DrawSensitiveCorrect": draw_correct
        }

        changed = any(
            not same_value(row[col], value)
            for col, value in updates.items()
        )

        if not changed:
            continue

        if pd.isna(row["ActualResult"]):
            updated_matches += 1

        else:
            corrected_results += 1

        for col, value in updates.items():

            history.at[idx, col] = value

        history.at[
            idx, "ResultUpdatedUTC"
        ] = timestamp

    report = {
        "Total Predictions": len(history),
        "New Results Updated": updated_matches,
        "Result Corrections": corrected_results,
        "Pending Matches": pending_matches,
        "Missing API Matches": missing_matches,
        "Completed Predictions": int(
            (
                history["ActualResult"].isin(
                    ["H", "D", "A"]
                )
                & history["MatchStatus"].eq(
                    "FINISHED"
                )
            ).sum()
        ),
        "Synchronization Successful": True
    }

    return history, report
