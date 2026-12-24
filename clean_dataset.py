
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

DATA_DIR = Path("data")

RAW_FILE = DATA_DIR / "elevator_dataset.csv"
CLEAN_FILE = DATA_DIR / "elevator_dataset_cleaned.csv"
AUDIT_FILE = DATA_DIR / "data_cleaning_audit.csv"

SENSOR_COLUMNS = [
    "ball-bearing",
    "humidity",
    "vibration"
]


def main():

    # --------------------------------------------------
    # 2. LOAD ORIGINAL DATASET
    # --------------------------------------------------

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

    print("\n========== DATA CLEANING ==========")
    print("Original dataset shape:", raw.shape)

    cleaned = pd.DataFrame(index=raw.index)
    audit_records = []

    # --------------------------------------------------
    # 3. CONVERT AND RECONSTRUCT SENSOR VALUES
    # --------------------------------------------------

    for column in SENSOR_COLUMNS:

        if column not in raw.columns:
            raise ValueError(
                f"Required sensor column missing: {column}"
            )

        original = raw[column].str.strip()
        original = original.replace("", pd.NA)

        numeric = pd.to_numeric(
            original,
            errors="coerce"
        )

        # Identify entries that were not valid numbers
        invalid_mask = original.notna() & numeric.isna()
        missing_mask = numeric.isna()

        invalid_count = int(invalid_mask.sum())

        # Interpolate missing readings using row order
        reconstructed = numeric.interpolate(
            method="linear",
            limit_area="inside"
        )

        # Do not silently extrapolate at the boundaries
        if reconstructed.isna().any():
            raise ValueError(
                f"Unresolved missing values in {column}. "
                "Inspect the beginning and end of the dataset."
            )

        # Save a separate record for every reconstructed value
        for index in numeric[missing_mask].index:

            audit_records.append({
                "row_index": int(index),
                "sensor": column,
                "original_value": str(
                    original.loc[index]
                ) if pd.notna(original.loc[index]) else "",
                "reconstructed_value": float(
                    reconstructed.loc[index]
                ),
                "method": "linear_interpolation"
            })

        cleaned[column] = reconstructed.astype(float)

        print(f"\nSensor: {column}")
        print("Invalid original entries:", invalid_count)
        print(
            "Reconstructed entries:",
            int(missing_mask.sum())
        )

    # --------------------------------------------------
    # 4. VALIDATE CLEANED DATA
    # --------------------------------------------------

    print("\n========== VALIDATION ==========")

    print("Cleaned dataset shape:", cleaned.shape)

    print("\nData types:")
    print(cleaned.dtypes)

    print("\nMissing values:")
    print(cleaned.isna().sum())

    if cleaned.isna().any().any():
        raise ValueError(
            "Cleaning failed: missing values remain."
        )

    print("\nStatistical summary:")
    print(cleaned.describe())

    # --------------------------------------------------
    # 5. SAVE CLEANED DATASET
    # --------------------------------------------------

    cleaned.to_csv(
        CLEAN_FILE,
        index=False,
        float_format="%.6f"
    )

    audit = pd.DataFrame(audit_records)

    audit.to_csv(
        AUDIT_FILE,
        index=False
    )

    print("\n========== FILES SAVED ==========")
    print("Cleaned dataset:", CLEAN_FILE.resolve())
    print("Cleaning audit:", AUDIT_FILE.resolve())
    print("Total reconstructed values:", len(audit_records))

    print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
