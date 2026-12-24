
from pathlib import Path

import pandas as pd

from src.anomaly_detector import ElevatorAnomalyDetector


BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR / "data" / "elevator_window_features.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "reports"
    / "model_evaluation"
    / "inference_smoke_test.csv"
)


# Load the final saved model
detector = ElevatorAnomalyDetector()

# Load existing feature vectors
features = pd.read_csv(FEATURE_FILE)

feature_columns = detector.feature_columns

# Run inference on all available feature vectors
predictions = []

for _, row in features.iterrows():

    feature_values = row[feature_columns].to_dict()

    result = detector.predict_features(
        feature_values
    )

    predictions.append({
        "window_id": row["window_id"],
        "start_time_seconds": row["start_time_seconds"],
        "anomaly_score": result["anomaly_score"],
        "threshold": result["threshold"],
        "prediction": result["prediction"]
    })


results = pd.DataFrame(predictions)

flagged = results[
    results["prediction"] == "ANOMALY_CANDIDATE"
]

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n========== INFERENCE TEST ==========")

print("Model loaded successfully.")
print("Total windows:", len(results))
print("Anomaly candidates:", len(flagged))

print(
    "Anomaly percentage:",
    round(len(flagged) / len(results) * 100, 2),
    "%"
)

print(
    "Decision threshold:",
    detector.threshold
)

print("\nFirst five predictions:")

print(
    results.head().to_string(index=False)
)

print("\nSaved report:")
print(OUTPUT_FILE.resolve())

print("\nINFERENCE TEST COMPLETED!")
