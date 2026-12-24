
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR / "data" / "elevator_window_features.csv"
)

PREDICTION_FILE = (
    BASE_DIR
    / "reports"
    / "model_evaluation"
    / "holdout_predictions.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "reports"
    / "model_evaluation"
    / "investigated_anomalies.csv"
)


# Load data
features = pd.read_csv(FEATURE_FILE)
predictions = pd.read_csv(PREDICTION_FILE)

# Join model predictions with their sensor features
df = features.merge(
    predictions[
        [
            "window_id",
            "anomaly_score",
            "prediction"
        ]
    ],
    on="window_id",
    how="inner",
    validate="one_to_one"
)

# Separate flagged and unflagged holdout observations
anomalies = df[
    df["prediction"] == "ANOMALY_CANDIDATE"
].sort_values(
    "anomaly_score",
    ascending=False
)

normal = df[
    df["prediction"] == "WITHIN_REFERENCE_RANGE"
]

print("\n========== ANOMALY INVESTIGATION ==========")

print("Flagged windows:", len(anomalies))
print("Unflagged holdout windows:", len(normal))

# Important features to examine
selected_features = [
    "ball-bearing_mean",
    "ball-bearing_std",
    "ball-bearing_range",
    "ball-bearing_slope",
    "humidity_mean",
    "vibration_mean",
    "vibration_std",
    "vibration_min",
    "vibration_max",
    "vibration_range",
    "vibration_rms",
    "vibration_slope"
]

print("\n========== FLAGGED SENSOR WINDOWS ==========")

columns_to_show = [
    "window_id",
    "start_time_seconds",
    "anomaly_score"
] + selected_features

print(
    anomalies[columns_to_show]
    .round(5)
    .to_string(index=False)
)

# Compare flagged windows with the unflagged holdout group
comparison = pd.DataFrame({
    "Anomaly candidates": anomalies[selected_features].median(),
    "Unflagged holdout": normal[selected_features].median()
})

comparison["Difference"] = (
    comparison["Anomaly candidates"]
    - comparison["Unflagged holdout"]
)

print("\n========== MEDIAN FEATURE COMPARISON ==========")

print(comparison.round(5).to_string())

# Save detailed investigation
anomalies[columns_to_show].to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nInvestigation saved to:")
print(OUTPUT_FILE.resolve())
