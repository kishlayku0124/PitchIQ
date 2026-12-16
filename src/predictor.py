
from pathlib import Path

import pandas as pd
import joblib

from . import feature_engine


class FootballPredictor:

    def __init__(self, model_path=None):

        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[1]
                / "football_model_v2.pkl"
            )

        self.artifact = joblib.load(model_path)

        self.model = self.artifact["model"]

        self.feature_columns = self.artifact[
            "feature_columns"
        ]

    def generate_features(
        self,
        home,
        away,
        date,
        history,
        season,
        season_teams=None
    ):

        if home == away:
            raise ValueError(
                "Teams must be different."
            )

        date = pd.Timestamp(date).normalize()

        state = feature_engine.reconstruct_history(
            history=history,
            prediction_date=date,
            season=season,
            season_teams=season_teams
        )

        team_stats = state["team_stats"]
        h2h_stats = state["h2h_stats"]
        season_table = state["season_table"]

        positions = (
            feature_engine.get_league_positions_v2(
                season_table
            )
        )

        if home not in season_table:
            raise ValueError(
                f"{home} is not in {season}"
            )

        if away not in season_table:
            raise ValueError(
                f"{away} is not in {season}"
            )

        home_stats = feature_engine.get_team(
            home, team_stats
        )

        away_stats = feature_engine.get_team(
            away, team_stats
        )

        match = {
            "Date": date,
            "HomeTeam": home,
            "AwayTeam": away,
            "Season": season,
            "FTR": None
        }

        feature = (
            feature_engine.calculate_features_v2(
                home,
                away,
                home_stats,
                away_stats,
                h2h_stats,
                positions[home],
                positions[away],
                match
            )
        )

        df = pd.DataFrame([feature])

        updated = (
            feature_engine.add_differential_features(df)
        )

        if updated is not None:
            df = updated

        return df[self.feature_columns]

    def predict(
        self,
        home,
        away,
        date,
        history,
        season=None,
        season_teams=None
    ):

        date = pd.Timestamp(date).normalize()

        if season is None:

            start_year = (
                date.year if date.month >= 8
                else date.year - 1
            )

            season = (
                f"{start_year}/"
                f"{str(start_year + 1)[-2:]}"
            )

        features = self.generate_features(
            home,
            away,
            date,
            history,
            season,
            season_teams
        )

        probabilities = self.model.predict_proba(
            features
        )[0]

        probability_map = {
            label: float(prob)
            for label, prob in zip(
                self.model.classes_,
                probabilities
            )
        }

        predicted_class = max(
            probability_map,
            key=probability_map.get
        )

        result_names = {
            "H": f"{home} Win",
            "D": "Draw",
            "A": f"{away} Win"
        }

        return {
            "Home Team": home,
            "Away Team": away,
            "Date": date.strftime("%Y-%m-%d"),
            "Season": season,
            "Home Win (%)": round(
                probability_map["H"] * 100, 2
            ),
            "Draw (%)": round(
                probability_map["D"] * 100, 2
            ),
            "Away Win (%)": round(
                probability_map["A"] * 100, 2
            ),
            "Prediction": result_names[predicted_class],
            "Confidence (%)": round(
                max(probability_map.values()) * 100, 2
            )
        }
