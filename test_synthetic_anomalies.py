
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_FILE = BASE_DIR / "data" / "elevator_dataset.csv"

FEATURE_FILE = (
    BASE_DIR / "data" / "elevator_window_features.csv"
)

REPORT_DIR = (
    BASE_DIR / "reports" / "model_evaluation"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

CONTAMINATION = 0.03
N_ESTIMATORS = 300
RANDOM_STATE = 42

SAMPLE_COUNT = 100
SAMPLE_RATE = 4


# ==================================================
# 2. LOAD ORIGINAL DATA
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

X = features[FEATURE_COLUMNS]

split_index = int(len(features) * 0.80)

train_df = features.iloc[:split_index]
holdout_df = features.iloc[split_index:]


# ==================================================
# 3. TRAIN REFERENCE MODEL
# ==================================================

model = IsolationForest(
    n_estimators=N_ESTIMATORS,
    max_samples="auto",
    contamination=CONTAMINATION,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("\nTraining reference Isolation Forest...")

model.fit(train_df[FEATURE_COLUMNS])

print("Reference model ready.")


# ==================================================
# 4. FEATURE EXTRACTION
# ==================================================

def extract_sensor_features(series):

    values = series.dropna()

    readings = values.to_numpy(dtype=float)

    positions = values.index.to_numpy(dtype=float)

    mean = np.mean(readings)
    std = np.std(readings)
    minimum = np.min(readings)
    maximum = np.max(readings)

    data_range = maximum - minimum

    rms = np.sqrt(np.mean(readings ** 2))

    relative_time = (
        positions - positions[0]
    ) / SAMPLE_RATE

    slope = np.polyfit(
        relative_time,
        readings,
        deg=1
    )[0]

    return {
        "mean": mean,
        "std": std,
        "min": minimum,
        "max": maximum,
        "range": data_range,
        "rms": rms,
        "slope": slope
    }


def extract_window_features(window):

    result = {}

    for sensor in SENSORS:

        sensor_features = extract_sensor_features(
            window[sensor]
        )

        for feature, value in sensor_features.items():

            result[f"{sensor}_{feature}"] = value

    return result


# ==================================================
# 5. CREATE CONTROLLED SCENARIOS
# ==================================================

def generate_scenarios(original):

    scenarios = {}

    # Baseline
    scenarios["baseline"] = original.copy()

    # Scenario 1: sustained vibration increase
    modified = original.copy()

    valid = modified["vibration"].notna()

    modified.loc[valid, "vibration"] += 8

    scenarios["vibration_shift"] = modified

    # Scenario 2: two sudden vibration spikes
    modified = original.copy()

    valid_indices = modified.index[
        modified["vibration"].notna()
    ].tolist()

    spike_positions = valid_indices[
        len(valid_indices) // 2:
        len(valid_indices) // 2 + 2
    ]

    modified.loc[
        spike_positions, "vibration"
    ] += 20

    scenarios["vibration_spike"] = modified

    # Scenario 3: gradually increasing vibration
    modified = original.copy()

    valid_indices = modified.index[
        modified["vibration"].notna()
    ].tolist()

    ramp = np.linspace(
        0,
        12,
        len(valid_indices)
    )

    modified.loc[
        valid_indices, "vibration"
    ] += ramp

    scenarios["vibration_ramp"] = modified

    # Scenario 4: ball-bearing level decrease
    modified = original.copy()

    valid = modified["ball-bearing"].notna()

    modified.loc[valid, "ball-bearing"] -= 5

    scenarios["bearing_shift"] = modified

    # Scenario 5: combined sensor changes
    modified = original.copy()

    valid_vibration = modified["vibration"].notna()
    valid_bearing = modified["ball-bearing"].notna()

    modified.loc[valid_vibration, "vibration"] += 8
    modified.loc[valid_bearing, "ball-bearing"] -= 5

    scenarios["combined_change"] = modified

    return scenarios


# ==================================================
# 6. SELECT HOLDOUT WINDOWS
# ==================================================

sampled = holdout_df.sample(
    n=min(SAMPLE_COUNT, len(holdout_df)),
    random_state=RANDOM_STATE
).sort_values("window_id")

records = []

print("\n========== SYNTHETIC ANOMALY TESTING ==========")

print("Selected original windows:", len(sampled))


# ==================================================
# 7. EXTRACT BASELINE AND INJECTED FEATURES
# ==================================================

for _, feature_row in sampled.iterrows():

    start = int(feature_row["start_row"])
    end = int(feature_row["end_row"]) + 1

    original_window = raw.iloc[start:end].copy()

    scenarios = generate_scenarios(original_window)

    for scenario_name, window in scenarios.items():

        feature_values = extract_window_features(window)

        record = {
            "window_id": int(feature_row["window_id"]),
            "scenario": scenario_name,
            **feature_values
        }

        records.append(record)


# ==================================================
# 8. EVALUATE MODEL
# ==================================================

test_df = pd.DataFrame(records)

test_X = test_df[FEATURE_COLUMNS]

predictions = model.predict(test_X)

scores = -model.score_samples(test_X)

threshold = -float(model.offset_)

test_df["anomaly_score"] = scores

test_df["threshold"] = threshold

test_df["prediction"] = np.where(
    predictions == -1,
    "ANOMALY_CANDIDATE",
    "WITHIN_REFERENCE_RANGE"
)


# ==================================================
# 9. SUMMARIZE EACH SCENARIO
# ==================================================

summary = []

for scenario_name, group in test_df.groupby("scenario"):

    flagged = int(
        (group["prediction"] == "ANOMALY_CANDIDATE").sum()
    )

    total = len(group)

    summary.append({
        "scenario": scenario_name,
        "windows_tested": total,
        "flagged_windows": flagged,
        "detection_rate_percent": flagged / total * 100,
        "mean_anomaly_score": group["anomaly_score"].mean()
    })


summary_df = pd.DataFrame(summary)

order = [
    "baseline",
    "vibration_shift",
    "vibration_spike",
    "vibration_ramp",
    "bearing_shift",
    "combined_change"
]

summary_df["sort_order"] = summary_df["scenario"].map(
    {name: index for index, name in enumerate(order)}
)

summary_df = (
    summary_df.sort_values("sort_order")
    .drop(columns="sort_order")
)


# ==================================================
# 10. SAVE REPORTS
# ==================================================

summary_df.to_csv(
    REPORT_DIR / "synthetic_anomaly_summary.csv",
    index=False
)

test_df.to_csv(
    REPORT_DIR / "synthetic_anomaly_details.csv",
    index=False
)


# ==================================================
# 11. DISPLAY RESULTS
# ==================================================

print("\n========== SYNTHETIC TEST RESULTS ==========")

print(
    summary_df.round(5).to_string(index=False)
)

print("\nDecision threshold:", round(threshold, 6))

print("\nReports saved:")

print(" - synthetic_anomaly_summary.csv")
print(" - synthetic_anomaly_details.csv")

print("\nSYNTHETIC TESTING COMPLETED!")
