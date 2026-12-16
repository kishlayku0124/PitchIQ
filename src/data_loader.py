
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

HISTORY_PATH = BASE_DIR / "data" / "historical_matches.csv"


def load_historical_data(path=None):

    if path is None:
        path = HISTORY_PATH

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "Date",
        "Season",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HS",
        "AS"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="raise"
    )

    df = df[
        df["FTR"].isin(["H", "D", "A"])
    ].copy()

    df = df.drop_duplicates(
        subset=["Date", "HomeTeam", "AwayTeam"]
    )

    df = df.sort_values(
        "Date",
        kind="stable"
    ).reset_index(drop=True)

    return df


def get_available_seasons(history):

    return sorted(
        history["Season"].unique().tolist()
    )


def get_season_teams(history, season):

    season_data = history[
        history["Season"] == season
    ]

    return sorted(
        set(season_data["HomeTeam"])
        | set(season_data["AwayTeam"])
    )


def get_latest_match_date(history):

    return history["Date"].max()
