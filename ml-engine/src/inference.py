
import joblib
import pandas as pd

from pathlib import Path


class SentryAIModel:

    FEATURES = [
        "smart_5_raw",
        "smart_9_raw",
        "smart_12_raw",
        "smart_194_raw",
        "smart_197_raw",
        "smart_198_raw",
        "smart_199_raw",
        "smart_193_raw"
    ]

    THRESHOLD = -0.05

    def __init__(self):

        model_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "isolation_forest_q1_2023.joblib"
        )

        self.pipeline = joblib.load(model_path)

        print("SentryAI model loaded successfully.")

    def predict(self, data: pd.DataFrame):

        missing_features = [
            feature for feature in self.FEATURES
            if feature not in data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        scores = self.pipeline.decision_function(
            data[self.FEATURES]
        )

        results = data.copy()

        results["anomaly_score"] = scores
        results["is_anomaly"] = scores < self.THRESHOLD

        return results
