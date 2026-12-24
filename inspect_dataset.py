
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/elevator_dataset.csv")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH.resolve()}")

# Load the original dataset
df = pd.read_csv(DATA_PATH, sep=";")
df.columns = df.columns.str.strip().str.lower()

print("\n========== RAW DATA ==========")
print("Dataset shape:", df.shape)
print("Original data types:")
print(df.dtypes)

# Convert sensor columns to numeric, identifying invalid values
numeric_columns = ["ball-bearing", "humidity", "vibration"]
invalid_values_found = False

for column in numeric_columns:
    original = df[column].astype("string").str.strip()
    converted = pd.to_numeric(original, errors="coerce")

    invalid_mask = original.notna() & converted.isna()
    invalid_count = int(invalid_mask.sum())

    print(f"\n--- {column} ---")
    print("Invalid values:", invalid_count)

    if invalid_count:
        invalid_values_found = True
        print("Examples of invalid entries:")
        print(original[invalid_mask].head(10).to_list())

    df[column] = converted

# Check whether numeric conversion introduced missing values
print("\n========== CONVERSION RESULTS ==========")
print("Updated data types:")
print(df.dtypes)

print("\nMissing values after conversion:")
print(df.isna().sum())

print("\nStatistical summary:")
print(df.describe())

if invalid_values_found:
    print("\nWARNING: Investigate invalid entries before training.")
else:
    print("\nSUCCESS: All sensor columns converted to numeric values.")

print("\n========== INSPECTION COMPLETE ==========")
