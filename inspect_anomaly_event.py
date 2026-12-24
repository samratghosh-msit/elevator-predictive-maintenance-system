
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots


# ================================================
# 1. FILE LOCATIONS
# ================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_FILE = BASE_DIR / "data" / "elevator_dataset.csv"

CLEAN_FILE = BASE_DIR / "data" / "elevator_dataset_cleaned.csv"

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
    / "anomaly_event_sensor_trace.html"
)

SAMPLE_RATE = 4


# ================================================
# 2. LOAD DATA
# ================================================

raw = pd.read_csv(
    RAW_FILE,
    sep=";",
    dtype="string"
)

raw.columns = raw.columns.str.strip().str.lower()

clean = pd.read_csv(CLEAN_FILE)

predictions = pd.read_csv(PREDICTION_FILE)

flagged = predictions[
    predictions["prediction"] == "ANOMALY_CANDIDATE"
].copy()

if flagged.empty:
    raise RuntimeError("No anomaly candidates found.")

# Determine the event inspection interval.
padding = 30 * SAMPLE_RATE

first_row = max(
    0,
    int(flagged["start_row"].min()) - padding
)

last_row = min(
    len(raw),
    int(flagged["end_row"].max()) + padding + 1
)

# Original numeric values, with corrupted entries retained as NaN.
sensors = [
    "ball-bearing",
    "humidity",
    "vibration"
]

for sensor in sensors:
    raw[sensor] = pd.to_numeric(
        raw[sensor].str.strip(),
        errors="coerce"
    )


# ================================================
# 3. EXTRACT EVENT PERIOD
# ================================================

raw_event = raw.iloc[first_row:last_row].copy()

clean_event = clean.iloc[first_row:last_row].copy()

time = np.arange(
    first_row,
    last_row
) / SAMPLE_RATE


# ================================================
# 4. CREATE THREE-PANEL CHART
# ================================================

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Ball-bearing sensor",
        "Humidity sensor",
        "Vibration sensor"
    ],
    vertical_spacing=0.10
)

for row, sensor in enumerate(sensors, start=1):

    # Continuous cleaned readings.
    fig.add_trace(
        go.Scatter(
            x=time,
            y=clean_event[sensor],
            mode="lines",
            name=f"{sensor} - cleaned",
            line=dict(width=1.5)
        ),
        row=row,
        col=1
    )

    # Original readings only.
    original_values = raw_event[sensor].to_numpy()

    valid = np.isfinite(original_values)

    fig.add_trace(
        go.Scatter(
            x=time[valid],
            y=original_values[valid],
            mode="markers",
            name=f"{sensor} - original",
            marker=dict(size=3),
        ),
        row=row,
        col=1
    )

    fig.update_yaxes(
        title_text=sensor,
        row=row,
        col=1
    )


# ================================================
# 5. MARK FLAGGED FIVE-SECOND WINDOWS
# ================================================

for _, event in flagged.iterrows():

    start_time = event["start_time_seconds"]

    end_time = (
        event["end_time_seconds"]
        + 1 / SAMPLE_RATE
    )

    fig.add_vrect(
        x0=start_time,
        x1=end_time,
        fillcolor="red",
        opacity=0.16,
        line_width=0,
        row="all",
        col=1
    )


# ================================================
# 6. CONFIGURE CHART
# ================================================

fig.update_xaxes(
    title_text="Elapsed time (seconds)",
    row=3,
    col=1
)

fig.update_layout(
    title="Sensor Investigation Around Anomaly Episode",
    height=950,
    template="plotly_white",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0
    )
)


# ================================================
# 7. SAVE
# ================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

fig.write_html(
    OUTPUT_FILE,
    include_plotlyjs=True
)

print("\n========== EVENT INVESTIGATION ==========")

print("Flagged windows:", len(flagged))

print("Inspection starts:", first_row / SAMPLE_RATE, "seconds")

print("Inspection ends:", last_row / SAMPLE_RATE, "seconds")

print("\nGenerated chart:")
print(OUTPUT_FILE.resolve())

print("\nEVENT VISUALIZATION COMPLETED!")
