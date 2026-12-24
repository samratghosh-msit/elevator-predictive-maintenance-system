
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class ElevatorAnomalyDetector:

    SENSORS = [
        "ball-bearing",
        "humidity",
        "vibration"
    ]

    STATISTICS = [
        "mean",
        "std",
        "min",
        "max",
        "range",
        "rms",
        "slope"
    ]

    def __init__(self, model_path=None):

        # Resolve model location
        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[1]
                / "models"
                / "elevator_isolation_forest.joblib"
            )

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        # Load trained model package
        package = joblib.load(model_path)

        if isinstance(package, dict):
            self.model = package["model"]
            self.feature_columns = package["feature_columns"]
            self.sample_rate = package.get("sample_rate", 4)
            self.window_seconds = package.get("window_seconds", 5)
        else:
            raise ValueError(
                "Unexpected model package format."
            )

        # Always derive the threshold from the fitted model.
        # Our anomaly score is -score_samples().
        self.threshold = -float(self.model.offset_)

        self.expected_samples = (
            self.sample_rate * self.window_seconds
        )

        self._validate_model()

    def _validate_model(self):

        expected_features = [
            f"{sensor}_{stat}"
            for sensor in self.SENSORS
            for stat in self.STATISTICS
        ]

        if self.feature_columns != expected_features:
            raise ValueError(
                "Model feature configuration does not match "
                "the inference implementation."
            )

    def extract_features(self, window):

        missing_sensors = [
            sensor for sensor in self.SENSORS
            if sensor not in window.columns
        ]

        if missing_sensors:
            raise ValueError(
                f"Missing sensor columns: {missing_sensors}"
            )

        if len(window) != self.expected_samples:
            raise ValueError(
                f"Expected {self.expected_samples} readings, "
                f"received {len(window)}."
            )

        feature_values = {}

        # Process each sensor separately
        for sensor in self.SENSORS:

            values = pd.to_numeric(
                window[sensor],
                errors="coerce"
            )

            valid_mask = values.notna().to_numpy()

            valid_values = values.dropna().to_numpy(
                dtype=float
            )

            minimum_valid = int(
                self.expected_samples * 0.90
            )

            if len(valid_values) < minimum_valid:
                raise ValueError(
                    f"Insufficient valid readings for {sensor}."
                )

            if not np.isfinite(valid_values).all():
                raise ValueError(
                    f"Invalid numeric readings for {sensor}."
                )

            # Preserve positions of missing measurements.
            positions = np.flatnonzero(valid_mask)

            elapsed = (
                positions - positions[0]
            ) / self.sample_rate

            mean = np.mean(valid_values)
            std = np.std(valid_values)
            minimum = np.min(valid_values)
            maximum = np.max(valid_values)

            data_range = maximum - minimum

            rms = np.sqrt(
                np.mean(valid_values ** 2)
            )

            slope = np.polyfit(
                elapsed,
                valid_values,
                deg=1
            )[0]

            calculated = {
                "mean": mean,
                "std": std,
                "min": minimum,
                "max": maximum,
                "range": data_range,
                "rms": rms,
                "slope": slope
            }

            for statistic, value in calculated.items():

                feature_values[
                    f"{sensor}_{statistic}"
                ] = float(value)

        return feature_values

    def predict_features(self, features):

        # Arrange features in the exact training order.
        feature_frame = pd.DataFrame(
            [features],
            columns=self.feature_columns
        )

        if feature_frame.isna().any().any():
            raise ValueError(
                "Feature vector contains missing values."
            )

        feature_matrix = feature_frame.to_numpy(
            dtype=float
        )

        if not np.isfinite(feature_matrix).all():
            raise ValueError(
                "Feature vector contains non-finite values."
            )

        # Higher values indicate more unusual observations.
        anomaly_score = float(
            -self.model.score_samples(feature_frame)[0]
        )

        prediction = (
            "ANOMALY_CANDIDATE"
            if anomaly_score > self.threshold
            else "WITHIN_REFERENCE_RANGE"
        )

        return {
            "prediction": prediction,
            "is_anomaly": prediction == "ANOMALY_CANDIDATE",
            "anomaly_score": anomaly_score,
            "threshold": self.threshold
        }

    def predict_window(self, window):

        features = self.extract_features(window)

        result = self.predict_features(features)

        result["features"] = features

        result["valid_readings"] = {
            sensor: int(
                pd.to_numeric(
                    window[sensor],
                    errors="coerce"
                ).notna().sum()
            )
            for sensor in self.SENSORS
        }

        return result
