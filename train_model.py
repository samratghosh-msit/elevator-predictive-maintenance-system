
from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.ensemble import IsolationForest


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR / "data" / "elevator_window_features.csv"
)

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = (
    BASE_DIR / "reports" / "model_evaluation"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = (
    MODEL_DIR / "elevator_isolation_forest.joblib"
)

METADATA_FILE = (
    MODEL_DIR / "model_metadata.json"
)

CONTAMINATION = 0.03
TRAIN_RATIO = 0.80

RANDOM_STATE = 42
N_ESTIMATORS = 300


# ==================================================
# 2. DEFINE THE FEATURES
# ==================================================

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

FEATURE_COLUMNS = [
    f"{sensor}_{stat}"
    for sensor in SENSORS
    for stat in STATISTICS
]


# ==================================================
# 3. LOAD FEATURE DATA
# ==================================================

print("\n========== MODEL TRAINING ==========")

if not FEATURE_FILE.exists():
    raise FileNotFoundError(
        f"Feature dataset not found: {FEATURE_FILE}"
    )

df = pd.read_csv(FEATURE_FILE)

if df.empty:
    raise ValueError("Feature dataset is empty.")

missing_columns = [
    column
    for column in FEATURE_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required features: {missing_columns}"
    )

df = df.sort_values(
    "start_time_seconds"
).reset_index(drop=True)

X = df[FEATURE_COLUMNS].copy()

if X.isna().any().any():
    raise ValueError(
        "Missing values found in model features."
    )

if not np.isfinite(X.to_numpy()).all():
    raise ValueError(
        "Non-finite values found in model features."
    )

print("Total windows:", len(X))
print("Total features:", len(FEATURE_COLUMNS))


# ==================================================
# 4. CHRONOLOGICAL TRAIN-HOLDOUT SPLIT
# ==================================================

split_index = int(len(df) * TRAIN_RATIO)

if split_index <= 0 or split_index >= len(df):
    raise ValueError("Invalid chronological split.")

train_df = df.iloc[:split_index].copy()
holdout_df = df.iloc[split_index:].copy()

X_train = train_df[FEATURE_COLUMNS]
X_holdout = holdout_df[FEATURE_COLUMNS]

print("\n========== DATA SPLIT ==========")

print("Training windows:", len(X_train))
print("Holdout windows:", len(X_holdout))

print(
    "Training ends at:",
    train_df["end_time_seconds"].iloc[-1],
    "seconds"
)

print(
    "Holdout starts at:",
    holdout_df["start_time_seconds"].iloc[0],
    "seconds"
)


# ==================================================
# 5. TRAIN EVALUATION MODEL
# ==================================================

evaluation_model = IsolationForest(
    n_estimators=N_ESTIMATORS,
    max_samples="auto",
    contamination=CONTAMINATION,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("\nTraining Isolation Forest...")

evaluation_model.fit(X_train)

print("Training completed!")


# ==================================================
# 6. EVALUATE TRAINING DATA
# ==================================================

train_predictions = evaluation_model.predict(X_train)

train_decision_scores = (
    evaluation_model.decision_function(X_train)
)

# Higher anomaly score = more unusual.
train_anomaly_scores = -train_decision_scores

train_anomaly_rate = np.mean(
    train_predictions == -1
) * 100


# ==================================================
# 7. EVALUATE CHRONOLOGICAL HOLDOUT
# ==================================================

holdout_predictions = evaluation_model.predict(X_holdout)

holdout_decision_scores = (
    evaluation_model.decision_function(X_holdout)
)

holdout_anomaly_scores = -holdout_decision_scores

holdout_anomaly_rate = np.mean(
    holdout_predictions == -1
) * 100


# ==================================================
# 8. CREATE HOLDOUT RESULTS
# ==================================================

holdout_results = holdout_df[
    [
        "window_id",
        "start_row",
        "end_row",
        "start_time_seconds",
        "end_time_seconds"
    ]
].copy()

holdout_results["anomaly_score"] = holdout_anomaly_scores

holdout_results["prediction"] = np.where(
    holdout_predictions == -1,
    "ANOMALY_CANDIDATE",
    "WITHIN_REFERENCE_RANGE"
)

holdout_results.to_csv(
    REPORT_DIR / "holdout_predictions.csv",
    index=False
)


# ==================================================
# 9. SAVE TOP ANOMALY CANDIDATES
# ==================================================

top_anomalies = holdout_results.sort_values(
    "anomaly_score",
    ascending=False
).head(20)

top_anomalies.to_csv(
    REPORT_DIR / "top_anomaly_candidates.csv",
    index=False
)


# ==================================================
# 10. PRINT EVALUATION SUMMARY
# ==================================================

print("\n========== EVALUATION RESULTS ==========")

print(
    f"Training anomaly candidates: "
    f"{train_anomaly_rate:.2f}%"
)

print(
    f"Holdout anomaly candidates: "
    f"{holdout_anomaly_rate:.2f}%"
)

print("\nTraining anomaly score percentiles:")

print(
    pd.Series(train_anomaly_scores)
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99])
)

print("\nHoldout anomaly score percentiles:")

print(
    pd.Series(holdout_anomaly_scores)
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99])
)

print("\nTop 20 holdout anomaly candidates:")

print(
    top_anomalies.to_string(index=False)
)


# ==================================================
# 11. GENERATE ANOMALY SCORE TIMELINE
# ==================================================

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=train_df["start_time_seconds"],
        y=train_anomaly_scores,
        mode="lines",
        name="Training scores"
    )
)

fig.add_trace(
    go.Scatter(
        x=holdout_df["start_time_seconds"],
        y=holdout_anomaly_scores,
        mode="lines",
        name="Holdout scores"
    )
)

fig.add_hline(
    y=0,
    line_dash="dash",
    annotation_text="Anomaly decision threshold"
)

fig.add_vline(
    x=holdout_df["start_time_seconds"].iloc[0],
    line_dash="dot",
    annotation_text="Holdout begins"
)

fig.update_layout(
    title="Isolation Forest Anomaly Score Timeline",
    xaxis_title="Elapsed time (seconds)",
    yaxis_title="Anomaly score (higher = more unusual)",
    template="plotly_white",
    height=550
)

fig.write_html(
    REPORT_DIR / "anomaly_score_timeline.html",
    include_plotlyjs=True
)


# ==================================================
# 12. GENERATE SCORE DISTRIBUTION
# ==================================================

fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=train_anomaly_scores,
        name="Training",
        opacity=0.70,
        nbinsx=40
    )
)

fig.add_trace(
    go.Histogram(
        x=holdout_anomaly_scores,
        name="Holdout",
        opacity=0.70,
        nbinsx=40
    )
)

fig.update_layout(
    title="Anomaly Score Distribution",
    xaxis_title="Anomaly score",
    yaxis_title="Number of windows",
    barmode="overlay",
    template="plotly_white",
    height=500
)

fig.write_html(
    REPORT_DIR / "anomaly_score_distribution.html",
    include_plotlyjs=True
)


# ==================================================
# 13. TRAIN FINAL DEPLOYMENT MODEL
# ==================================================

# After the chronological diagnostic, fit the model
# on all usable windows for local application use.

deployment_model = IsolationForest(
    n_estimators=N_ESTIMATORS,
    max_samples="auto",
    contamination=CONTAMINATION,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

deployment_model.fit(X)

model_package = {
    "model": deployment_model,
    "feature_columns": FEATURE_COLUMNS,
    "window_seconds": 5,
    "sample_rate": 4,
    "contamination": CONTAMINATION,
    "anomaly_score_threshold": float(-deployment_model.offset_)
}

joblib.dump(
    model_package,
    MODEL_FILE
)


# ==================================================
# 14. SAVE MODEL METADATA
# ==================================================

metadata = {
    "algorithm": "Isolation Forest",
    "n_estimators": N_ESTIMATORS,
    "contamination": CONTAMINATION,
    "random_state": RANDOM_STATE,
    "total_windows": len(df),
    "training_windows": len(X_train),
    "holdout_windows": len(X_holdout),
    "training_anomaly_rate_percent": float(
        train_anomaly_rate
    ),
    "holdout_anomaly_rate_percent": float(
        holdout_anomaly_rate
    ),
    "feature_count": len(FEATURE_COLUMNS),
    "features": FEATURE_COLUMNS,
    "window_seconds": 5,
    "sample_rate_hz": 4,
    "training_method": "Unsupervised",
    "holdout_strategy": "Chronological 80/20",
    "final_model_fit": "All available feature windows",
    "verified_failure_labels_available": False,
    "threshold_note": (
        "3% is a provisional contamination setting, "
        "not an observed elevator failure rate."
    )
}

with open(
    METADATA_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ==================================================
# 15. COMPLETION
# ==================================================

print("\n========== MODEL SAVED ==========")

print("Model:", MODEL_FILE.resolve())

print("Metadata:", METADATA_FILE.resolve())

print("\nEvaluation reports:")

print(" - holdout_predictions.csv")
print(" - top_anomaly_candidates.csv")
print(" - anomaly_score_timeline.html")
print(" - anomaly_score_distribution.html")

print("\nMODEL TRAINING COMPLETED!")
