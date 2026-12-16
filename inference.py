
"""
Football Match Predictor V3
Standalone inference engine.

Loads previously trained models without retraining.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import softmax


PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "v3"
    / "football_model_v3.joblib"
)


def load_model_artifact_v3(model_path=MODEL_PATH):

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    required_keys = {
        "version",
        "ensemble_models",
        "inference_config",
        "feature_columns",
        "class_order",
        "label_encoder"
    }

    missing = required_keys - set(artifact)

    if missing:
        raise ValueError(
            f"Missing artifact keys: {missing}"
        )

    if str(artifact["version"]) != "3.0":
        raise ValueError("Unexpected model version.")

    return artifact


model_artifact_v3 = load_model_artifact_v3()

v3_inference_config = model_artifact_v3[
    "inference_config"
]

advanced_trained_v3 = model_artifact_v3[
    "ensemble_models"
]

label_encoder_v3 = model_artifact_v3[
    "label_encoder"
]

classes_v3 = np.asarray(
    v3_inference_config["class_order"]
)

draw_idx_v3 = np.where(
    classes_v3 == "D"
)[0][0]



def temperature_scale_v3(probabilities, temperature):

    probabilities = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-12,
        1.0
    )

    logits = np.log(probabilities)

    calibrated = softmax(
        logits / temperature,
        axis=1
    )

    return calibrated


def draw_sensitive_predict_v3(probabilities, weight):

    scores = probabilities.copy()

    scores[:, draw_idx_v3] *= weight

    return classes_v3[np.argmax(scores, axis=1)]


def prediction_strength_v3(confidence):

    if confidence >= 65:
        return "Strong"

    elif confidence >= 55:
        return "Moderate"

    elif confidence >= 45:
        return "Weak"

    return "Very Uncertain"


def predict_features_v3(features, calibrated=None):

    config = v3_inference_config

    required_columns = config["feature_columns"]

    missing = [
        col for col in required_columns
        if col not in features.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    features = features[required_columns].copy()

    if features.isna().any().any():
        raise ValueError("Missing feature values detected.")

    classes = np.asarray(config["class_order"])

    combined = np.zeros(
        (len(features), len(classes))
    )

    for name, weight in config["model_weights"].items():

        model = advanced_trained_v3[name]

        probabilities = model.predict_proba(features)

        model_classes = np.asarray(model.classes_)

        if np.issubdtype(
            model_classes.dtype,
            np.number
        ):
            model_classes = (
                label_encoder_v3.inverse_transform(
                    model_classes.astype(int)
                )
            )

        indices = [
            np.where(model_classes == c)[0][0]
            for c in classes
        ]

        combined += (
            weight * probabilities[:, indices]
        )

    combined /= combined.sum(
        axis=1,
        keepdims=True
    )

    if calibrated is None:
        calibrated = config["default_calibration"]

    if calibrated:

        combined = softmax(
            np.log(
                np.clip(combined, 1e-15, 1.0)
            ) / config["temperature"],
            axis=1
        )

        draw_weight = config["calibrated_draw_weight"]

    else:

        draw_weight = config["draw_weight"]

    decision_scores = combined.copy()

    draw_idx = np.where(classes == "D")[0][0]

    decision_scores[:, draw_idx] *= draw_weight

    standard_predictions = classes[
        combined.argmax(axis=1)
    ]

    draw_sensitive_predictions = classes[
        decision_scores.argmax(axis=1)
    ]

    results = pd.DataFrame({

        "Home Win (%)":
            combined[:, np.where(classes == "H")[0][0]] * 100,

        "Draw (%)":
            combined[:, draw_idx] * 100,

        "Away Win (%)":
            combined[:, np.where(classes == "A")[0][0]] * 100,

        "Standard Prediction":
            standard_predictions,

        "Draw Sensitive Prediction":
            draw_sensitive_predictions,

        "Confidence (%)":
            combined.max(axis=1) * 100

    }, index=features.index)

    return results

