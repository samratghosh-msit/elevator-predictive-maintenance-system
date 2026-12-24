
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_FILE = BASE_DIR / "data" / "elevator_dataset.csv"

OUTPUT_FILE = (
    BASE_DIR / "data" / "elevator_window_features.csv"
)

SAMPLE_RATE = 4

WINDOW_SECONDS = 5

WINDOW_SIZE = SAMPLE_RATE * WINDOW_SECONDS

# Require at least 90% original observations per sensor.
MIN_VALID_SAMPLES = int(WINDOW_SIZE * 0.90)

SENSORS = [
    "ball-bearing",
    "humidity",
    "vibration"
]


# ==================================================
# 2. LOAD ORIGINAL DATA
# ==================================================

if not RAW_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {RAW_FILE.resolve()}"
    )

raw = pd.read_csv(
    RAW_FILE,
    sep=";",
    dtype="string"
)

raw.columns = raw.columns.str.strip().str.lower()

# Convert invalid date-like values to NaN.
# We deliberately do NOT load interpolated values.
data = pd.DataFrame(index=raw.index)

for sensor in SENSORS:

    data[sensor] = pd.to_numeric(
        raw[sensor].str.strip(),
        errors="coerce"
    )


# ==================================================
# 3. FEATURE EXTRACTION FUNCTION
# ==================================================

def extract_sensor_features(values):

    values = values.dropna()

    readings = values.to_numpy(dtype=float)

    sample_positions = (
        values.index.to_numpy(dtype=float)
    )

    if len(readings) < MIN_VALID_SAMPLES:
        raise ValueError(
            "Insufficient original observations."
        )

    mean = np.mean(readings)

    std = np.std(readings)

    minimum = np.min(readings)

    maximum = np.max(readings)

    data_range = maximum - minimum

    rms = np.sqrt(np.mean(readings ** 2))

    # Time is relative to the beginning of this window.
    time_seconds = (
        sample_positions - sample_positions[0]
    ) / SAMPLE_RATE

    slope = np.polyfit(
        time_seconds,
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


# ==================================================
# 4. CREATE TIME WINDOWS
# ==================================================

features = []

total_windows = len(data) // WINDOW_SIZE

skipped_windows = 0

print("\n========== FEATURE ENGINEERING ==========")

print("Total observations:", len(data))
print("Window duration:", WINDOW_SECONDS, "seconds")
print("Samples per window:", WINDOW_SIZE)
print("Total possible windows:", total_windows)

for window_id, start in enumerate(
    range(0, total_windows * WINDOW_SIZE, WINDOW_SIZE)
):

    end = start + WINDOW_SIZE

    window = data.iloc[start:end]

    # Check original data availability.
    valid_counts = window[SENSORS].count()

    if (valid_counts < MIN_VALID_SAMPLES).any():

        skipped_windows += 1
        continue

    row = {
        "window_id": window_id,
        "start_row": start,
        "end_row": end - 1,
        "start_time_seconds": start / SAMPLE_RATE,
        "end_time_seconds": (end - 1) / SAMPLE_RATE
    }

    # Extract seven features for each sensor.
    for sensor in SENSORS:

        sensor_features = extract_sensor_features(
            window[sensor]
        )

        for feature_name, value in sensor_features.items():

            row[f"{sensor}_{feature_name}"] = value

        row[f"{sensor}_valid_fraction"] = (
            valid_counts[sensor] / WINDOW_SIZE
        )

    features.append(row)


# ==================================================
# 5. CREATE FEATURE DATAFRAME
# ==================================================

feature_df = pd.DataFrame(features)

if feature_df.empty:
    raise RuntimeError(
        "No valid windows were generated."
    )

# Extract the actual ML features.
FEATURE_COLUMNS = [
    column
    for column in feature_df.columns
    if any(
        column.startswith(sensor + "_")
        for sensor in SENSORS
    )
    and not column.endswith("_valid_fraction")
]

if len(FEATURE_COLUMNS) != 21:
    raise RuntimeError(
        f"Expected 21 ML features; got {len(FEATURE_COLUMNS)}."
    )

if feature_df[FEATURE_COLUMNS].isna().any().any():
    raise RuntimeError(
        "Missing values found in extracted features."
    )

if not np.isfinite(
    feature_df[FEATURE_COLUMNS].to_numpy()
).all():

    raise RuntimeError(
        "Non-finite values found in extracted features."
    )


# ==================================================
# 6. SAVE RESULTS
# ==================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

feature_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==================================================
# 7. DISPLAY SUMMARY
# ==================================================

print("\n========== RESULTS ==========")

print("Total possible windows:", total_windows)

print("Retained windows:", len(feature_df))

print("Skipped windows:", skipped_windows)

print("Number of ML features:", len(FEATURE_COLUMNS))

print("\nFirst five feature vectors:")

print(
    feature_df[
        ["window_id"] + FEATURE_COLUMNS
    ].head().round(4).to_string(index=False)
)

print("\nFeature statistics:")

print(
    feature_df[FEATURE_COLUMNS]
    .describe()
    .round(4)
)

print("\nOutput saved to:")

print(OUTPUT_FILE.resolve())

print("\nFEATURE ENGINEERING COMPLETED!")
