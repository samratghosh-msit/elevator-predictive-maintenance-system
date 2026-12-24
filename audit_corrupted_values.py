
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/elevator_dataset.csv")

# Read everything as strings to preserve original values
df = pd.read_csv(DATA_PATH, sep=";", dtype="string")
df.columns = df.columns.str.strip().str.lower()

sensor_columns = ["ball-bearing", "humidity", "vibration"]

for column in sensor_columns:
    numeric = pd.to_numeric(df[column], errors="coerce")

    # Find non-empty values that cannot be read as numbers
    invalid = df[column].notna() & numeric.isna()
    indices = df.index[invalid].tolist()

    print("\n" + "=" * 65)
    print(f"SENSOR: {column}")
    print(f"Invalid entries: {len(indices)}")
    print("=" * 65)

    # Show up to 20 examples with surrounding readings
    for idx in indices[:20]:
        start = max(0, idx - 2)
        end = min(len(df) - 1, idx + 2)

        print(f"\nCorrupted row index: {idx}")
        print(df.loc[start:end, [column]].to_string())

        # Show nearest valid numeric values
        previous = numeric.loc[:idx - 1].dropna()
        following = numeric.loc[idx + 1:].dropna()

        prev_value = previous.iloc[-1] if not previous.empty else None
        next_value = following.iloc[0] if not following.empty else None

        print("Previous valid reading:", prev_value)
        print("Next valid reading:", next_value)

    if len(indices) > 20:
        print(f"\nShowing first 20 of {len(indices)} corrupted entries.")
