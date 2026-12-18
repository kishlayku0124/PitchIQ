
"""
Football Match Predictor V3
Standalone Prediction Pipeline

Connects the data, feature and inference engines
without requiring model retraining.
"""

from pathlib import Path

import time
import numpy as np
import pandas as pd

import data_engine
import feature_engine
import inference


PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "v3"
    / "football_model_v3.joblib"
)


def configure_pipeline_v3(api_key=None, history=None):
    """
    Configure standalone runtime dependencies.
    """

    data_engine.configure_api_v3(api_key)

    data_engine.configure_history_v3(history)


def refresh_database_v3(season_start=2026, *, history_override=None, persist_history=True):
    return data_engine.refresh_database_v3(
        season_start=season_start,
        history_override=history_override,
        persist_history=persist_history
    )


def generate_refreshed_features_v3(
    refresh_result,
    number_of_matches=10
):
    feature_engine.configure_feature_history_v3(
        refresh_result["history"]
    )

    return feature_engine.generate_refreshed_features_v3(
        refresh_result=refresh_result,
        number_of_matches=number_of_matches
    )


def predict_features_v3(features, calibrated=None):
    return inference.predict_features_v3(
        features,
        calibrated=calibrated
    )



def run_prediction_pipeline_v3(
    number_of_matches=10,
    season_start=2026,
    calibrated=None,
    *,
    history_override=None,
    persist_history=True
):

    start_time = time.time()

    if number_of_matches < 1:
        raise ValueError(
            "Number of matches must be positive."
        )

    print("=" * 65)
    print("FOOTBALL MATCH PREDICTOR V3")
    print("AUTOMATIC PREDICTION PIPELINE")
    print("=" * 65)

    # STEP 1: Refresh database

    print("\n[1/4] Refreshing historical database...")

    refresh = refresh_database_v3(
        season_start=season_start,
        history_override=history_override,
        persist_history=persist_history
    )

    # STEP 2: Reconstruct features

    print("\n[2/4] Reconstructing match features...")

    feature_result = generate_refreshed_features_v3(
        refresh_result=refresh,
        number_of_matches=number_of_matches
    )

    fixtures = feature_result["fixtures"].reset_index(
        drop=True
    )

    features = feature_result["features"].reset_index(
        drop=True
    )

    # STEP 3: Model inference

    print("\n[3/4] Running V3 ensemble inference...")

    predictions = predict_features_v3(
        features,
        calibrated=calibrated
    ).reset_index(drop=True)

    assert len(predictions) == len(fixtures)

    probability_columns = [
        "Home Win (%)",
        "Draw (%)",
        "Away Win (%)"
    ]

    probabilities = predictions[
        probability_columns
    ].to_numpy(dtype=float)

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        100,
        atol=0.02
    )

    assert (
        (probabilities >= 0)
        & (probabilities <= 100)
    ).all()

    # STEP 4: Build final dashboard

    print("\n[4/4] Building prediction dashboard...")

    dashboard = predictions.copy()

    dashboard.insert(
        0, "MatchID", fixtures["MatchID"]
    )

    dashboard.insert(
        1, "Matchday", fixtures["Matchday"]
    )

    dashboard.insert(
        2, "KickoffIST", fixtures["KickoffIST"]
    )

    dashboard.insert(
        3, "Home Team", fixtures["HomeTeam"]
    )

    dashboard.insert(
        4, "Away Team", fixtures["AwayTeam"]
    )

    dashboard["Match"] = (
        dashboard["Home Team"]
        + " vs "
        + dashboard["Away Team"]
    )

    def outcome_name(row, column):

        outcome = row[column]

        if outcome == "H":
            return row["Home Team"]

        elif outcome == "A":
            return row["Away Team"]

        elif outcome == "D":
            return "Draw"

        raise ValueError(
            f"Invalid prediction: {outcome}"
        )

    dashboard["Predicted Winner"] = dashboard.apply(
        lambda row: outcome_name(
            row, "Standard Prediction"
        ),
        axis=1
    )

    dashboard["Draw Sensitive Outcome"] = (
        dashboard.apply(
            lambda row: outcome_name(
                row, "Draw Sensitive Prediction"
            ),
            axis=1
        )
    )

    # Poisson goal probabilities

    dashboard["Over 2.5 Goals (%)"] = (
        features["PoissonOver25"] * 100
    )

    dashboard["BTTS (%)"] = (
        features["PoissonBTTS"] * 100
    )

    # Format kickoff time

    dashboard["Kickoff"] = (
        pd.to_datetime(
            dashboard["KickoffIST"],
            utc=True
        )
        .dt.tz_convert("Asia/Kolkata")
        .dt.strftime("%d %b | %I:%M %p")
    )

    assert not dashboard["MatchID"].duplicated().any()

    execution_time = round(
        time.time() - start_time, 2
    )

    report = {
        "Model Version": "3.0",
        "Historical Matches": len(refresh["history"]),
        "Latest History Date": feature_result["history_date"],
        "Features": features.shape[1],
        "Predictions Generated": len(dashboard),
        "Execution Time (s)": execution_time,
        "Pipeline Successful": True
    }

    print("\n" + "=" * 65)
    print("AUTOMATIC PREDICTION PIPELINE REPORT")
    print("=" * 65)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nPIPELINE COMPLETED SUCCESSFULLY!")

    return {
        "dashboard": dashboard,
        "features": features,
        "predictions": predictions,
        "refresh": refresh,
        "report": report
    }

