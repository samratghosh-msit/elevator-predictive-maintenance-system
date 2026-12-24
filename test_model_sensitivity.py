
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.ensemble import IsolationForest


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURE_FILE = (
    BASE_DIR / "data" / "elevator_window_features.csv"
)

REPORT_DIR = (
    BASE_DIR / "reports" / "model_evaluation"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CONTAMINATION_LEVELS = [0.01, 0.03, 0.05]

TRAIN_RATIO = 0.80

N_ESTIMATORS = 300

RANDOM_STATE = 42

SENSORS = [
    "ball-bearing",
    "humidity",
    "vibration"
]

STATISTICS = [
    "mean", "std", "min", "max",
    "range", "rms", "slope"
]

FEATURE_COLUMNS = [
    f"{sensor}_{stat}"
    for sensor in SENSORS
    for stat in STATISTICS
]


# ==================================================
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(FEATURE_FILE)

df = df.sort_values(
    "start_time_seconds"
).reset_index(drop=True)

X = df[FEATURE_COLUMNS]

if X.isna().any().any():
    raise ValueError("Missing feature values detected.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid numeric feature detected.")

split_index = int(len(df) * TRAIN_RATIO)

train_df = df.iloc[:split_index].copy()
holdout_df = df.iloc[split_index:].copy()

X_train = train_df[FEATURE_COLUMNS]
X_holdout = holdout_df[FEATURE_COLUMNS]


# ==================================================
# 3. COMPARE TRAINING AND HOLDOUT DISTRIBUTIONS
# ==================================================

print("\n========== TEMPORAL FEATURE SHIFT ==========")

feature_comparison = pd.DataFrame(index=FEATURE_COLUMNS)

feature_comparison["train_mean"] = X_train.mean()
feature_comparison["holdout_mean"] = X_holdout.mean()

feature_comparison["train_median"] = X_train.median()
feature_comparison["holdout_median"] = X_holdout.median()

feature_comparison["median_difference"] = (
    feature_comparison["holdout_median"]
    - feature_comparison["train_median"]
)

feature_comparison["train_std"] = X_train.std()
feature_comparison["holdout_std"] = X_holdout.std()

feature_comparison.to_csv(
    REPORT_DIR / "feature_drift_comparison.csv"
)

print(
    feature_comparison.round(4).to_string()
)


# ==================================================
# 4. TEST DIFFERENT CONTAMINATION SETTINGS
# ==================================================

summary = []

holdout_results = holdout_df[
    [
        "window_id",
        "start_time_seconds",
        "end_time_seconds"
    ]
].copy()

score_series = None

thresholds = {}

print("\n========== SENSITIVITY TESTING ==========")

for contamination in CONTAMINATION_LEVELS:

    print(
        f"\nTesting contamination = {contamination:.0%}"
    )

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples="auto",
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train)

    train_predictions = model.predict(X_train)

    holdout_predictions = model.predict(X_holdout)

    # Higher score indicates a more unusual observation.
    train_scores = -model.score_samples(X_train)

    holdout_scores = -model.score_samples(X_holdout)

    # Convert sklearn's offset to our score convention.
    threshold = -float(model.offset_)

    # Verify predictions using the original model method.
    manual_predictions = np.where(
        holdout_scores > threshold,
        -1,
        1
    )

    if not np.array_equal(
        manual_predictions,
        holdout_predictions
    ):
        raise RuntimeError(
            "Manual threshold does not match model predictions."
        )

    train_flagged = int(
        np.sum(train_predictions == -1)
    )

    holdout_flagged = int(
        np.sum(holdout_predictions == -1)
    )

    train_rate = (
        train_flagged / len(X_train)
    ) * 100

    holdout_rate = (
        holdout_flagged / len(X_holdout)
    ) * 100

    # Save predictions for this setting.
    setting_name = (
        f"anomaly_{int(contamination * 100)}pct"
    )

    holdout_results[setting_name] = (
        holdout_predictions == -1
    )

    thresholds[contamination] = threshold

    if score_series is None:
        score_series = holdout_scores.copy()

    summary.append({
        "contamination": contamination,
        "threshold": threshold,
        "train_flagged": train_flagged,
        "train_anomaly_rate_percent": train_rate,
        "holdout_flagged": holdout_flagged,
        "holdout_anomaly_rate_percent": holdout_rate
    })


# ==================================================
# 5. DISPLAY SUMMARY
# ==================================================

summary_df = pd.DataFrame(summary)

print("\n========== SENSITIVITY RESULTS ==========")

print(
    summary_df.round(5).to_string(index=False)
)

summary_df.to_csv(
    REPORT_DIR / "sensitivity_summary.csv",
    index=False
)

holdout_results.to_csv(
    REPORT_DIR / "sensitivity_holdout_predictions.csv",
    index=False
)


# ==================================================
# 6. PLOT RAW HOLDOUT SCORES AND THRESHOLDS
# ==================================================

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=holdout_df["start_time_seconds"],
        y=score_series,
        mode="lines",
        name="Holdout outlier scores"
    )
)

for contamination, threshold in thresholds.items():

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        annotation_text=f"{contamination:.0%} threshold"
    )

fig.update_layout(
    title="Isolation Forest Contamination Sensitivity",
    xaxis_title="Elapsed time (seconds)",
    yaxis_title="Outlier score (higher = more unusual)",
    template="plotly_white",
    height=600
)

fig.write_html(
    REPORT_DIR / "sensitivity_thresholds.html",
    include_plotlyjs=True
)


# ==================================================
# 7. COMPLETION
# ==================================================

print("\n========== SENSITIVITY TEST COMPLETED ==========")

print("Generated files:")

print(" - sensitivity_summary.csv")
print(" - sensitivity_holdout_predictions.csv")
print(" - feature_drift_comparison.csv")
print(" - sensitivity_thresholds.html")

print("\nReports saved to:")
print(REPORT_DIR.resolve())
