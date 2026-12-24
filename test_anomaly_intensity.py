
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE = Path(__file__).resolve().parent

RAW_FILE = BASE / "data" / "elevator_dataset.csv"
FEATURE_FILE = BASE / "data" / "elevator_window_features.csv"

REPORT_DIR = BASE / "reports" / "model_evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["ball-bearing", "humidity", "vibration"]

STATISTICS = [
    "mean", "std", "min", "max",
    "range", "rms", "slope"
]

FEATURES = [
    f"{sensor}_{stat}"
    for sensor in SENSORS
    for stat in STATISTICS
]

CONTAMINATION = 0.03
WINDOW_SIZE = 20
SAMPLE_RATE = 4


# ==================================================
# 2. LOAD DATA
# ==================================================

raw = pd.read_csv(
    RAW_FILE,
    sep=";",
    dtype="string"
)

raw.columns = raw.columns.str.strip().str.lower()

for sensor in SENSORS:
    raw[sensor] = pd.to_numeric(
        raw[sensor].str.strip(),
        errors="coerce"
    )

features = pd.read_csv(FEATURE_FILE)

features = features.sort_values(
    "start_time_seconds"
).reset_index(drop=True)

split = int(len(features) * 0.80)

training = features.iloc[:split]
holdout = features.iloc[split:]

X_train = training[FEATURES]


# ==================================================
# 3. TRAIN REFERENCE MODEL
# ==================================================

model = IsolationForest(
    n_estimators=300,
    max_samples="auto",
    contamination=CONTAMINATION,
    random_state=42,
    n_jobs=-1
)

print("\nTraining reference model...")

model.fit(X_train)

threshold = -float(model.offset_)

print("Training completed.")
print("Anomaly threshold:", round(threshold, 6))

print("Holdout windows:", len(holdout))


# ==================================================
# 4. FEATURE EXTRACTION
# ==================================================

def extract_features(window):

    result = {}

    for sensor in SENSORS:

        series = window[sensor].dropna()

        values = series.to_numpy(dtype=float)
        positions = series.index.to_numpy(dtype=float)

        if len(values) < 18:
            raise ValueError("Insufficient original readings.")

        mean = np.mean(values)
        std = np.std(values)
        minimum = np.min(values)
        maximum = np.max(values)

        data_range = maximum - minimum

        rms = np.sqrt(np.mean(values ** 2))

        elapsed = (
            positions - positions[0]
        ) / SAMPLE_RATE

        slope = np.polyfit(
            elapsed,
            values,
            1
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

        for stat, value in calculated.items():
            result[f"{sensor}_{stat}"] = value

    return result


# ==================================================
# 5. DEFINE CONTROLLED MODIFICATIONS
# ==================================================

SCENARIOS = [
    ("baseline", "none", 0),
    ("vibration_shift_8", "vibration_shift", 8),
    ("vibration_shift_15", "vibration_shift", 15),
    ("vibration_shift_25", "vibration_shift", 25),
    ("vibration_spike_20", "vibration_spike", 20),
    ("vibration_spike_40", "vibration_spike", 40),
    ("vibration_spike_60", "vibration_spike", 60),
    ("vibration_ramp_12", "vibration_ramp", 12),
    ("vibration_ramp_20", "vibration_ramp", 20),
    ("vibration_ramp_30", "vibration_ramp", 30),
    ("bearing_shift_5", "bearing_shift", 5),
    ("bearing_shift_10", "bearing_shift", 10),
    ("bearing_shift_15", "bearing_shift", 15),
    ("combined_change", "combined", 15)
]


def modify_window(original, modification, magnitude):

    window = original.copy()

    vibration_valid = window["vibration"].notna()
    bearing_valid = window["ball-bearing"].notna()

    vibration_indices = window.index[vibration_valid].tolist()
    bearing_indices = window.index[bearing_valid].tolist()

    if modification == "none":
        pass

    elif modification == "vibration_shift":

        window.loc[
            vibration_valid, "vibration"
        ] += magnitude

    elif modification == "vibration_spike":

        middle = len(vibration_indices) // 2

        spike_indices = vibration_indices[
            max(0, middle - 1):middle + 1
        ]

        window.loc[
            spike_indices, "vibration"
        ] += magnitude

    elif modification == "vibration_ramp":

        additions = np.linspace(
            0,
            magnitude,
            len(vibration_indices)
        )

        window.loc[
            vibration_indices, "vibration"
        ] += additions

    elif modification == "bearing_shift":

        window.loc[
            bearing_valid, "ball-bearing"
        ] -= magnitude

    elif modification == "combined":

        window.loc[
            vibration_valid, "vibration"
        ] += magnitude

        window.loc[
            bearing_valid, "ball-bearing"
        ] -= 5

    return window


# ==================================================
# 6. TEST EVERY HOLDOUT WINDOW
# ==================================================

records = []

print("\n========== INTENSITY TESTING ==========")

for _, row in holdout.iterrows():

    start = int(row["start_row"])
    end = int(row["end_row"]) + 1

    original_window = raw.iloc[start:end].copy()

    # Reset index while preserving the relative position
    # of any missing observations.
    original_window = original_window.reset_index(drop=True)

    if len(original_window) != WINDOW_SIZE:
        continue

    for scenario_name, modification, magnitude in SCENARIOS:

        modified = modify_window(
            original_window,
            modification,
            magnitude
        )

        vector = extract_features(modified)

        records.append({
            "window_id": int(row["window_id"]),
            "scenario": scenario_name,
            **vector
        })


# ==================================================
# 7. SCORE ALL EXPERIMENTS
# ==================================================

test_df = pd.DataFrame(records)

test_X = test_df[FEATURES]

scores = -model.score_samples(test_X)

predictions = model.predict(test_X)

test_df["anomaly_score"] = scores

test_df["is_anomaly"] = (
    predictions == -1
)

test_df["threshold"] = threshold


# ==================================================
# 8. CALCULATE SCENARIO RESULTS
# ==================================================

summary = []

for scenario, group in test_df.groupby(
    "scenario",
    sort=False
):

    total = len(group)

    flagged = int(group["is_anomaly"].sum())

    summary.append({
        "scenario": scenario,
        "windows_tested": total,
        "flagged_windows": flagged,
        "detection_rate_percent": (
            flagged / total * 100
        ),
        "mean_anomaly_score": (
            group["anomaly_score"].mean()
        ),
        "median_anomaly_score": (
            group["anomaly_score"].median()
        )
    })


summary_df = pd.DataFrame(summary)

print("\n========== INTENSITY TEST RESULTS ==========")

print(
    summary_df.round(5).to_string(index=False)
)


# ==================================================
# 9. SAVE REPORTS
# ==================================================

summary_df.to_csv(
    REPORT_DIR / "anomaly_intensity_summary.csv",
    index=False
)

test_df.to_csv(
    REPORT_DIR / "anomaly_intensity_details.csv",
    index=False
)

print("\nReports saved:")

print(" - anomaly_intensity_summary.csv")
print(" - anomaly_intensity_details.csv")

print("\nINTENSITY TESTING COMPLETED!")
