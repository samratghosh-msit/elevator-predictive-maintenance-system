
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

RAW_FILE = BASE_DIR / "data" / "elevator_dataset.csv"
CLEAN_FILE = BASE_DIR / "data" / "elevator_dataset_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "reports" / "model_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["ball-bearing", "humidity", "vibration"]

# Dataset documentation specifies 4 samples per second
SAMPLE_RATE = 4


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

raw = pd.read_csv(RAW_FILE, sep=";", dtype="string")
clean = pd.read_csv(CLEAN_FILE)

raw.columns = raw.columns.str.strip().str.lower()
clean.columns = clean.columns.str.strip().str.lower()

if list(raw.columns) != SENSORS:
    raise ValueError("Unexpected raw dataset columns.")

if list(clean.columns) != SENSORS:
    raise ValueError("Unexpected cleaned dataset columns.")

if len(raw) != len(clean):
    raise ValueError("Raw and cleaned dataset sizes differ.")

if clean.isna().any().any():
    raise ValueError("Cleaned dataset still contains missing values.")

if not all(np.isfinite(clean[c]).all() for c in SENSORS):
    raise ValueError("Non-finite values found in cleaned dataset.")


# --------------------------------------------------
# 3. IDENTIFY ORIGINAL CORRUPTED VALUES
# --------------------------------------------------

original_numeric = pd.DataFrame(index=raw.index)
corrupted_masks = {}

for column in SENSORS:

    values = raw[column].str.strip()

    numeric = pd.to_numeric(
        values,
        errors="coerce"
    )

    corrupted = values.notna() & numeric.isna()

    original_numeric[column] = numeric
    corrupted_masks[column] = corrupted


# --------------------------------------------------
# 4. FIND CONSECUTIVE CORRUPTED SEQUENCES
# --------------------------------------------------

def find_runs(mask):

    indices = np.flatnonzero(mask.to_numpy())

    if len(indices) == 0:
        return []

    groups = np.split(
        indices,
        np.where(np.diff(indices) > 1)[0] + 1
    )

    return [
        (int(group[0]), int(group[-1]), len(group))
        for group in groups
    ]


print("\n========== DATA QUALITY ANALYSIS ==========")

gap_records = []

for column in SENSORS:

    runs = find_runs(corrupted_masks[column])

    print(f"\nSensor: {column}")
    print("Corrupted observations:",
          int(corrupted_masks[column].sum()))

    print("Number of corrupted sequences:", len(runs))

    if runs:

        longest = max(runs, key=lambda item: item[2])

        print("Longest consecutive gap:", longest[2], "samples")
        print("Longest gap row range:", longest[0], "-", longest[1])

    for start, end, length in runs:

        gap_records.append({
            "sensor": column,
            "start_row": start,
            "end_row": end,
            "gap_length": length,
            "start_elapsed_seconds": start / SAMPLE_RATE,
            "end_elapsed_seconds": end / SAMPLE_RATE
        })


# Save gap report

gap_report = pd.DataFrame(gap_records)

gap_report.to_csv(
    OUTPUT_DIR / "missing_gap_report.csv",
    index=False
)

affected_rows = pd.DataFrame(corrupted_masks).any(axis=1).sum()

print("\nRows affected by at least one corrupted sensor:",
      int(affected_rows))


# --------------------------------------------------
# 5. STATISTICAL ANALYSIS
# --------------------------------------------------

print("\n========== SENSOR STATISTICS ==========")

print(clean.describe().round(4))

print("\nPearson Correlation Matrix:")
print(clean.corr(method="pearson").round(4))

print("\nSpearman Correlation Matrix:")
print(clean.corr(method="spearman").round(4))


# --------------------------------------------------
# 6. SENSOR TIME-SERIES VISUALIZATION
# --------------------------------------------------

fig = make_subplots(
    rows=3,
    cols=1,
    subplot_titles=[
        "Ball-bearing Sensor",
        "Humidity Sensor",
        "Vibration Sensor"
    ],
    vertical_spacing=0.10
)

# Downsample for smoother browser rendering.
sampled_indices = np.arange(0, len(clean), 25)

elapsed_seconds = sampled_indices / SAMPLE_RATE

for row, column in enumerate(SENSORS, start=1):

    fig.add_trace(
        go.Scatter(
            x=elapsed_seconds,
            y=clean[column].iloc[sampled_indices],
            mode="lines",
            name=column,
            connectgaps=False
        ),
        row=row,
        col=1
    )

    fig.update_yaxes(
        title_text=column,
        row=row,
        col=1
    )

fig.update_xaxes(
    title_text="Elapsed time (seconds)",
    row=3,
    col=1
)

fig.update_layout(
    title="Elevator Sensor Time-Series Analysis",
    height=900,
    template="plotly_white",
    showlegend=False
)

fig.write_html(
    OUTPUT_DIR / "sensor_time_series.html",
    include_plotlyjs=True
)


# --------------------------------------------------
# 7. SENSOR DISTRIBUTIONS
# --------------------------------------------------

fig = make_subplots(
    rows=3,
    cols=1,
    subplot_titles=[
        "Ball-bearing Distribution",
        "Humidity Distribution",
        "Vibration Distribution"
    ]
)

for row, column in enumerate(SENSORS, start=1):

    fig.add_trace(
        go.Histogram(
            x=clean[column],
            name=column,
            nbinsx=60
        ),
        row=row,
        col=1
    )

fig.update_layout(
    title="Distribution of Elevator Sensor Readings",
    height=900,
    template="plotly_white",
    showlegend=False
)

fig.write_html(
    OUTPUT_DIR / "sensor_distributions.html",
    include_plotlyjs=True
)


# --------------------------------------------------
# 8. CORRELATION HEATMAP
# --------------------------------------------------

correlation = clean.corr(method="pearson")

fig = go.Figure(
    data=go.Heatmap(
        z=correlation.values,
        x=correlation.columns,
        y=correlation.index,
        colorscale="RdBu",
        zmid=0,
        text=np.round(correlation.values, 3),
        texttemplate="%{text}"
    )
)

fig.update_layout(
    title="Sensor Correlation Heatmap",
    template="plotly_white"
)

fig.write_html(
    OUTPUT_DIR / "sensor_correlation.html",
    include_plotlyjs=True
)


# --------------------------------------------------
# 9. VISUALIZE LARGEST RECONSTRUCTED GAPS
# --------------------------------------------------

affected_sensors = [
    column for column in SENSORS
    if corrupted_masks[column].any()
]

fig = make_subplots(
    rows=len(affected_sensors),
    cols=1,
    subplot_titles=[
        f"{column}: Original vs Reconstructed Readings"
        for column in affected_sensors
    ]
)

for row, column in enumerate(affected_sensors, start=1):

    runs = find_runs(corrupted_masks[column])

    start, end, _ = max(
        runs,
        key=lambda item: item[2]
    )

    left = max(0, start - 12)
    right = min(len(raw) - 1, end + 12)

    indices = np.arange(left, right + 1)
    seconds = indices / SAMPLE_RATE

    # Continuous cleaned series
    fig.add_trace(
        go.Scatter(
            x=seconds,
            y=clean[column].iloc[left:right + 1],
            mode="lines",
            name="Cleaned series"
        ),
        row=row,
        col=1
    )

    # Original available measurements
    valid = ~corrupted_masks[column].iloc[left:right + 1].to_numpy()

    fig.add_trace(
        go.Scatter(
            x=seconds[valid],
            y=original_numeric[column].iloc[left:right + 1][valid],
            mode="markers",
            name="Original readings",
            marker=dict(symbol="circle-open", size=7)
        ),
        row=row,
        col=1
    )

    # Reconstructed measurements
    missing = corrupted_masks[column].iloc[left:right + 1].to_numpy()

    fig.add_trace(
        go.Scatter(
            x=seconds[missing],
            y=clean[column].iloc[left:right + 1][missing],
            mode="markers",
            name="Reconstructed readings",
            marker=dict(symbol="x", size=10)
        ),
        row=row,
        col=1
    )

fig.update_layout(
    title="Inspection of the Longest Reconstructed Gaps",
    height=750,
    template="plotly_white"
)

fig.write_html(
    OUTPUT_DIR / "reconstruction_comparison.html",
    include_plotlyjs=True
)


# --------------------------------------------------
# 10. COMPLETION
# --------------------------------------------------

print("\n========== EDA COMPLETED ==========")

print("Reports saved to:")
print(OUTPUT_DIR.resolve())

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.glob("*.html")):
    print("-", file.name)

print("-", "missing_gap_report.csv")
