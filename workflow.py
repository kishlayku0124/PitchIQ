
"""
Football Match Predictor V3
Standalone Production Workflow Engine.

Responsibilities:
- Configure the prediction pipeline
- Generate upcoming match predictions
- Prepare storage-compatible dashboards
- Synchronize completed match results
- Save eligible pre-kickoff predictions
- Evaluate prediction history
- Return frontend-ready outputs

Importing this module does not execute the workflow.
"""

import time

import numpy as np
import pandas as pd

import data_engine
import pipeline

MODEL_VERSION_V3 = "3.0"


def prepare_storage_dashboard_v3(
    dashboard,
    features
):

    if not isinstance(dashboard, pd.DataFrame):
        raise TypeError("Dashboard must be a DataFrame.")

    if not isinstance(features, pd.DataFrame):
        raise TypeError("Features must be a DataFrame.")

    if dashboard.empty:
        raise ValueError("Dashboard is empty.")

    if len(dashboard) != len(features):
        raise ValueError(
            "Dashboard and feature row counts differ."
        )

    if not dashboard.index.equals(features.index):
        raise ValueError(
            "Dashboard and feature indices are not aligned."
        )

    if not dashboard.index.is_unique:
        raise ValueError("Duplicate row indices detected.")

    if not dashboard.columns.is_unique:
        raise ValueError("Duplicate dashboard columns.")

    if not features.columns.is_unique:
        raise ValueError("Duplicate feature columns.")

    if "MatchID" not in dashboard.columns:
        raise ValueError("MatchID is missing.")

    if dashboard["MatchID"].isna().any():
        raise ValueError("Missing MatchIDs detected.")

    if dashboard["MatchID"].duplicated().any():
        raise ValueError("Duplicate MatchIDs detected.")

    # Required source features

    required_features = [
        "ExpectedHomeGoals",
        "ExpectedAwayGoals",
        "PoissonMostLikelyHomeGoals",
        "PoissonMostLikelyAwayGoals"
    ]

    missing_features = [
        col for col in required_features
        if col not in features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing score features: {missing_features}"
        )

    # Preserve original dashboard

    enhanced = dashboard.copy(deep=True)

    score_features = features[
        required_features
    ].apply(
        pd.to_numeric,
        errors="raise"
    )

    values = score_features.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite score features detected."
        )

    if (values < 0).any():
        raise ValueError(
            "Negative score features detected."
        )

    # Expected goals

    expected_home = score_features[
        "ExpectedHomeGoals"
    ]

    expected_away = score_features[
        "ExpectedAwayGoals"
    ]

    # Most likely Poisson score

    home_goals = score_features[
        "PoissonMostLikelyHomeGoals"
    ]

    away_goals = score_features[
        "PoissonMostLikelyAwayGoals"
    ]

    if (
        (home_goals % 1 != 0).any()
        or (away_goals % 1 != 0).any()
    ):
        raise ValueError(
            "Most likely goals must be integers."
        )

    additions = {
        "Expected Home Goals": expected_home,
        "Expected Away Goals": expected_away,
        "Most Likely Score": (
            home_goals.astype(int).astype(str)
            + "-"
            + away_goals.astype(int).astype(str)
        )
    }

    # Add columns without silently overwriting data

    for column, values in additions.items():

        if column in enhanced.columns:

            pd.testing.assert_series_equal(
                enhanced[column],
                values,
                check_names=False,
                check_dtype=False
            )

        else:

            enhanced[column] = values

    # Validate final storage compatibility

    required_dashboard_columns = [
        "MatchID",
        "Home Team",
        "Away Team",
        "Home Win (%)",
        "Draw (%)",
        "Away Win (%)",
        "Standard Prediction",
        "Draw Sensitive Prediction",
        "Expected Home Goals",
        "Expected Away Goals",
        "Most Likely Score",
        "Over 2.5 Goals (%)",
        "BTTS (%)"
    ]

    missing_columns = [
        col
        for col in required_dashboard_columns
        if col not in enhanced.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing storage columns: {missing_columns}"
        )

    # Ensure every original column remains unchanged

    pd.testing.assert_frame_equal(
        dashboard,
        enhanced[dashboard.columns]
    )

    return enhanced



# ============================================================
# CONFIGURE WORKFLOW
# ============================================================

def configure_workflow_v3(api_key=None, history=None):

    return pipeline.configure_pipeline_v3(
        api_key=api_key,
        history=history
    )


# ============================================================
# PREPARE TRACKING RECORDS
# ============================================================

def prepare_prediction_records_v3(pipeline_output):

    dashboard = pipeline_output["dashboard"]
    features = pipeline_output["features"]
    fixtures = pipeline_output["refresh"]["fixtures"]

    if dashboard.empty:

        return pd.DataFrame(
            columns=data_engine.PREDICTION_COLUMNS_V3
        )

    enhanced = prepare_storage_dashboard_v3(
        dashboard=dashboard,
        features=features
    )

    # Validate fixture identities.
    if fixtures["MatchID"].isna().any():
        raise ValueError("Missing fixture IDs.")

    if fixtures["MatchID"].duplicated().any():
        raise ValueError("Duplicate fixture IDs.")

    lookup = fixtures.set_index(
        "MatchID",
        drop=False
    )

    ids = enhanced["MatchID"].tolist()

    missing_ids = [
        match_id
        for match_id in ids
        if match_id not in lookup.index
    ]

    if missing_ids:
        raise ValueError(
            f"Missing fixture IDs: {missing_ids}"
        )

    selected = lookup.loc[ids].reset_index(drop=True)

    if (
        selected["HomeTeam"].tolist()
        != enhanced["Home Team"].tolist()
    ):
        raise ValueError("Home team alignment mismatch.")

    if (
        selected["AwayTeam"].tolist()
        != enhanced["Away Team"].tolist()
    ):
        raise ValueError("Away team alignment mismatch.")

    # Production always uses the actual UTC clock.
    # Expired fixtures are rejected by the original builder.

    records = data_engine.build_prediction_records_v3(
        dashboard=enhanced,
        fixtures=selected
    )

    if list(records.columns) != list(
        data_engine.PREDICTION_COLUMNS_V3
    ):
        raise ValueError("Prediction record schema mismatch.")

    return records


# ============================================================
# PERFORMANCE SUMMARY
# ============================================================

def summarize_workflow_performance_v3(history):

    completed = history.loc[
        history["MatchStatus"].eq("FINISHED")
        &
        history["ActualResult"].isin(["H", "D", "A"])
    ].copy()

    total = len(history)
    completed_count = len(completed)

    report = {
        "Evaluation Available": completed_count > 0,
        "Total Predictions": total,
        "Completed Predictions": completed_count,
        "Unresolved Predictions": total - completed_count,
        "Standard Accuracy (%)": None,
        "Draw Sensitive Accuracy (%)": None,
        "Multiclass Log Loss": None,
        "Multiclass Brier Score": None
    }

    if completed.empty:
        return report

    actual = completed["ActualResult"].to_numpy()

    standard = completed[
        "StandardPrediction"
    ].to_numpy()

    draw_sensitive = completed[
        "DrawSensitivePrediction"
    ].to_numpy()

    report["Standard Accuracy (%)"] = round(
        float(np.mean(standard == actual) * 100),
        2
    )

    report["Draw Sensitive Accuracy (%)"] = round(
        float(np.mean(draw_sensitive == actual) * 100),
        2
    )

    probability_columns = [
        "HomeWinProbability",
        "DrawProbability",
        "AwayWinProbability"
    ]

    probabilities = completed[
        probability_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid stored probabilities.")

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Stored probabilities out of range.")

    row_sums = probabilities.sum(
        axis=1,
        keepdims=True
    )

    if not np.allclose(
        row_sums,
        1.0,
        atol=0.0002
    ):
        raise ValueError("Stored probabilities do not sum to 1.")

    probabilities = probabilities / row_sums

    labels = np.array(["H", "D", "A"])

    targets = (
        actual[:, None] == labels[None, :]
    ).astype(float)

    # Log loss
    clipped = np.clip(
        probabilities,
        1e-15,
        1.0
    )

    log_loss = -np.mean(
        np.sum(
            targets * np.log(clipped),
            axis=1
        )
    )

    # Multiclass Brier score
    brier_score = np.mean(
        np.sum(
            (probabilities - targets) ** 2,
            axis=1
        )
    )

    report["Multiclass Log Loss"] = round(
        float(log_loss),
        6
    )

    report["Multiclass Brier Score"] = round(
        float(brier_score),
        6
    )

    return report


# ============================================================
# PERFORMANCE ANALYTICS
# ============================================================

def summarize_workflow_analytics_v3(history):

    completed = history.loc[
        history["MatchStatus"].eq("FINISHED")
        &
        history["ActualResult"].isin(["H", "D", "A"])
    ].copy()

    completed = completed.sort_values(
        ["KickoffUTC", "MatchID"]
    ).reset_index(drop=True)

    completed["Standard Hit"] = (
        completed["StandardPrediction"]
        == completed["ActualResult"]
    ).astype(int)

    completed["Draw Sensitive Hit"] = (
        completed["DrawSensitivePrediction"]
        == completed["ActualResult"]
    ).astype(int)

    completed["Standard Cumulative Accuracy (%)"] = (
        completed["Standard Hit"].expanding().mean() * 100
    )

    completed["Draw Sensitive Cumulative Accuracy (%)"] = (
        completed["Draw Sensitive Hit"].expanding().mean() * 100
    )

    outcomes = ["H", "D", "A"]

    outcome_distribution = pd.DataFrame({
        "Outcome": outcomes,

        "Actual": [
            int(completed["ActualResult"].eq(x).sum())
            for x in outcomes
        ],

        "Standard": [
            int(completed["StandardPrediction"].eq(x).sum())
            for x in outcomes
        ],

        "Draw Sensitive": [
            int(
                completed["DrawSensitivePrediction"]
                .eq(x).sum()
            )
            for x in outcomes
        ]
    })

    return {
        "completed_predictions": completed,
        "accuracy_history": completed[
            [
                "MatchID",
                "KickoffUTC",
                "Standard Cumulative Accuracy (%)",
                "Draw Sensitive Cumulative Accuracy (%)"
            ]
        ].copy(),
        "outcome_distribution": outcome_distribution
    }


# ============================================================
# PROCESS FRESH PIPELINE OUTPUT
# ============================================================

def _finalize_workflow_v3(
    pipeline_output,
    save_predictions=False,
    *,
    prediction_history_override=None
):
    if prediction_history_override is not None and save_predictions:
        raise ValueError("External prediction history cannot be saved locally.")

    dashboard = pipeline_output["dashboard"].copy(deep=True)

    features = pipeline_output["features"].copy(deep=True)

    refresh = pipeline_output["refresh"]

    fixtures = refresh["fixtures"].copy(deep=True)

    # --------------------------------------------------------
    # 1. PREPARE DASHBOARD
    # --------------------------------------------------------

    if not dashboard.empty:

        dashboard = prepare_storage_dashboard_v3(
            dashboard=dashboard,
            features=features
        )

        probability_mapping = {
            "H": "Home Win (%)",
            "D": "Draw (%)",
            "A": "Away Win (%)"
        }

        dashboard["Selected Confidence (%)"] = [
            row[
                probability_mapping[
                    row["Draw Sensitive Prediction"]
                ]
            ]
            for _, row in dashboard.iterrows()
        ]

    # --------------------------------------------------------
    # 2. CONSTRUCT ELIGIBLE PREDICTION RECORDS
    # --------------------------------------------------------

    new_records = prepare_prediction_records_v3(
        pipeline_output
    )

    # --------------------------------------------------------
    # 3. SYNCHRONIZE ACTUAL RESULTS
    # --------------------------------------------------------

    if save_predictions:

        synchronized_history, result_report = (
            data_engine.persist_prediction_results_v3(
                api_data=fixtures
            )
        )

    else:

        original_history = (
            data_engine.load_prediction_history_v3()
            if prediction_history_override is None
            else prediction_history_override.copy(deep=True)
        )

        synchronized_history, result_report = (
            data_engine.synchronize_prediction_results_v3(
                prediction_history=original_history,
                api_data=fixtures
            )
        )

    # --------------------------------------------------------
    # 4. SAVE NEW PREDICTIONS
    # --------------------------------------------------------

    if save_predictions:

        # Recheck the actual clock immediately before saving.
        # A fixture may have kicked off during synchronization.

        now = pd.Timestamp.now(tz="UTC")

        kickoff = pd.to_datetime(
            new_records["KickoffUTC"],
            format="mixed",
            utc=True
        )

        new_records = new_records.loc[
            kickoff > now
        ].copy()

        stored_history, save_report = (
            data_engine.save_predictions_v3(
                new_records
            )
        )

        final_history = (
            data_engine.load_prediction_history_v3()
        )

    else:

        final_history = synchronized_history.copy(deep=True)

        existing_ids = set(
            final_history["MatchID"].astype(int)
        )

        eligible_new = ~new_records["MatchID"].astype(
            int
        ).isin(existing_ids)

        save_report = {
            "Previous Predictions": len(final_history),
            "New Predictions Added": 0,
            "Eligible New Predictions": int(
                eligible_new.sum()
            ),
            "Existing Predictions Preserved": len(
                final_history
            ),
            "Duplicates Skipped": int(
                (~eligible_new).sum()
            ),
            "Total Predictions": len(final_history),
            "Database Saved": False,
            "Backup": None
        }

    if final_history["MatchID"].duplicated().any():
        raise ValueError("Duplicate stored prediction IDs.")

    # --------------------------------------------------------
    # 5. PERFORMANCE MONITORING
    # --------------------------------------------------------

    performance = summarize_workflow_performance_v3(
        final_history
    )

    analytics = summarize_workflow_analytics_v3(
        final_history
    )

    # --------------------------------------------------------
    # 6. WORKFLOW OUTPUT
    # --------------------------------------------------------

    report = {
        "Model Version": MODEL_VERSION_V3,
        "Historical Matches": len(refresh["history"]),
        "Historical Data Through": (
            refresh["history"]["Date"].max()
        ),
        "Engineered Features": features.shape[1],
        "Predictions Generated": len(dashboard),
        "Eligible Tracking Records": len(new_records),
        "New Predictions Saved": save_report[
            "New Predictions Added"
        ],
        "Total Stored Predictions": len(final_history),
        "Completed Predictions": performance[
            "Completed Predictions"
        ],
        "Unresolved Predictions": performance[
            "Unresolved Predictions"
        ],
        "Live Evaluation Available": performance[
            "Evaluation Available"
        ],
        "Prediction Writes Enabled": save_predictions,
        "Workflow Successful": True
    }

    return {
        "dashboard": dashboard,
        "features": features,
        "predictions": pipeline_output["predictions"],
        "new_records": new_records,
        "prediction_history": final_history,
        "refresh": refresh,
        "pipeline_report": pipeline_output["report"],
        "result_report": result_report,
        "save_report": save_report,
        "performance": performance,
        "analytics": analytics,
        "report": report
    }


# ============================================================
# PUBLIC PRODUCTION ENTRY POINT
# ============================================================

def run_football_workflow_v3(
    number_of_matches=10,
    season_start=2026,
    calibrated=None,
    save_predictions=False,
    *,
    history_override=None,
    persist_history=True,
    prediction_history_override=None
):

    if save_predictions and (history_override is not None or prediction_history_override is not None or not persist_history):
        raise ValueError("Cloud workflow cannot save predictions locally.")
    if (
        isinstance(number_of_matches, bool)
        or not isinstance(number_of_matches, int)
        or number_of_matches < 1
    ):
        raise ValueError(
            "number_of_matches must be a positive integer."
        )

    if not isinstance(save_predictions, bool):
        raise TypeError(
            "save_predictions must be a boolean."
        )

    start = time.perf_counter()

    pipeline_output = pipeline.run_prediction_pipeline_v3(
        number_of_matches=number_of_matches,
        season_start=season_start,
        calibrated=calibrated,
        history_override=history_override,
        persist_history=persist_history
    )

    result = _finalize_workflow_v3(
        pipeline_output=pipeline_output,
        save_predictions=save_predictions,
        prediction_history_override=prediction_history_override
    )

    result["report"]["Season"] = (
        f"{season_start}/{str(season_start + 1)[-2:]}"
    )

    result["report"]["Execution Time (s)"] = round(
        time.perf_counter() - start,
        2
    )

    return result

