# Elevator Predictive Maintenance & Management System

An unsupervised machine learning prototype and role-based maintenance management dashboard built with **Python**, **Scikit-learn (Isolation Forest)**, **Streamlit**, **Plotly**, and **SQLite**.

This project bridges time-series sensor anomaly detection on elevator doors with an operational maintenance workflow for both **Facility Technicians** and **Building Residents**.

> **Disclaimer:** This is an offline, dataset-driven prototype using a public elevator-door dataset replay. It is not connected to live elevator hardware or IoT sensors, and its anomaly alerts indicate unusual statistical patterns rather than confirmed mechanical failures or safety certifications.

---

## Key Features

### Role-Based Access Control (RBAC)
- **Authentication Module (`src/auth_manager.py`):** SQLite-backed user store with SHA-256 password hashing and Streamlit session-state management.
- **1-Click Viva/Demo Login:** Instant login buttons for both **Technician** and **Resident** personas.

### Facility Technician Portal
- **Overview (`📊 Overview`):** High-level KPIs (analysed windows, anomaly candidates, active ML tickets, resident complaints), interactive anomaly score scatter plot across the dataset, and a **Consolidated Anomaly Episodes** table (grouping nearby flagged windows within a 10-second gap to reduce alert fatigue).
- **Sensor Monitoring (`📈 Sensor Monitoring`):** Synchronized 3-channel Plotly telemetry (`ball-bearing`, `humidity`, `vibration`) with 5-second window replay controls (`Previous`, `Next`, and timeline slider) and one-click maintenance ticket generation.
- **Maintenance Center (`🛠️ Maintenance Center`):**
  - Manage automated Isolation Forest work orders (`Open`, `Inspection Pending`, `Under Maintenance`, `Resolved`) and log technician diagnostic notes.
  - Search and filter resident complaints by name, apartment number, report code, keyword, status, or severity.
- **Inspection Evidence (`📷 Inspection Evidence`):** Upload, preview, sanitize (via Pillow), and attach inspection photographs to maintenance tickets.
- **Model & Dataset Specifications (`🧠 Model & Dataset Specifications`):** Transparent summary of hyperparameters, windowing parameters, and system limitations.

### Resident Service Portal
- **Live Elevator Health Banner:** Displays operational status or active maintenance notices for `ELV-01`.
- **Issue Reporting:** Submit complaints by category and severity with optional smartphone photo attachment.
- **Request History & Withdrawal:** Track technician notes/status updates or withdraw requests (which automatically removes the SQLite record and deletes the attached image file from disk).
- **Safety Guidelines:** Quick safety guidance for building occupants.

---

## Dataset & Machine Learning Pipeline

- **Dataset:** Public elevator-door predictive maintenance dataset published on Zenodo by Cristian Axenie and Stefano Bortoli (Huawei Munich Research Center), sampled at **4 Hz** across **112,001 observations** (`ball-bearing`, `humidity`, and `vibration` sensors).
- **Data Hygiene (`audit_corrupted_values.py`, `clean_dataset.py`):**
  - Identified **5,777** corrupted non-numeric entries (`535` in `ball-bearing`, `5,242` in `vibration`).
  - Reconstructed missing/invalid values via linear interpolation strictly for continuous UI plotting (`data/elevator_dataset_cleaned.csv`).
  - Excluded windows lacking sufficient valid original readings from ML feature extraction to avoid training on interpolated values.
- **Feature Engineering (`prepare_features.py`):**
  - Segmented time-series into **5-second windows** (20 samples at 4 Hz), retaining **5,062** valid windows.
  - Extracted **7 features per sensor** (`mean`, `std`, `min`, `max`, `range`, `rms`, `slope`) = **21 engineered features**.
- **Model (`train_model.py`, `src/anomaly_detector.py`):**
  - Unsupervised **Isolation Forest** (`n_estimators=300`, `contamination=0.03`, `random_state=42`).
  - Evaluated using a chronological **80:20 split** (`4,049` training windows, `1,013` holdout windows).

### Experimental Validation Summary
Because the dataset does not include verified failure labels, evaluation focused on sensitivity and controlled fault injection rather than supervised accuracy:
- **Contamination Sensitivity (`test_model_sensitivity.py`):**
  - `1%` contamination: `0` holdout windows flagged (`0.00%`)
  - `3%` contamination: `10` holdout windows flagged (`0.99%`)
  - `5%` contamination: `85` holdout windows flagged (`8.39%`)
- **Synthetic Disturbance Intensity (`test_anomaly_intensity.py`):**
  - `+25` vibration shift across holdout windows: `14.12%` detection rate (`143 / 1013` windows)
  - `+30` vibration ramp across holdout windows: `27.15%` detection rate (`275 / 1013` windows)

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (`IsolationForest`), Joblib |
| Web Dashboard | Streamlit |
| Visualization | Plotly |
| Local Database | SQLite (`sqlite3`) |
| Image Handling | Pillow (`PIL`) |

---

## Project Structure

```text
├── .streamlit/
│   └── config.toml                 # Streamlit theme & UI configuration
├── data/
│   ├── elevator_dataset.csv        # Raw public elevator-door dataset
│   ├── elevator_dataset_cleaned.csv# Interpolated dataset for continuous display
│   ├── elevator_window_features.csv# 5,062 clean 5s windows (21 features)
│   └── data_cleaning_audit.csv     # Audit log of corrupted source entries
├── models/
│   ├── elevator_isolation_forest.joblib # Trained Isolation Forest bundle
│   └── model_metadata.json         # Model hyperparameters & feature metadata
├── reports/
│   └── model_evaluation/           # EDA plots, sensitivity & synthetic test outputs
├── src/
│   ├── __init__.py
│   ├── anomaly_detector.py         # Feature extraction & Isolation Forest inference
│   ├── auth_manager.py             # User table, SHA-256 auth & demo accounts
│   └── ticket_manager.py           # SQLite CRUD for ML tickets & resident reports
├── app.py                          # Main Streamlit dual-portal application
├── app.bat                         # Windows Command Prompt launcher
├── run.ps1                         # Windows PowerShell launcher
├── analyze_dataset.py              # Exploratory Data Analysis (EDA) script
├── audit_corrupted_values.py       # Corrupted sensor value audit
├── clean_dataset.py                # Linear interpolation cleaning for display
├── inspect_dataset.py              # Initial dataset schema inspection
├── prepare_features.py             # 5-second windowing & 21-feature extraction
├── train_model.py                  # Isolation Forest training & serialization
├── test_inference.py               # Model loading & single-window smoke test
├── test_model_sensitivity.py       # Contamination threshold sensitivity tests
├── test_synthetic_anomalies.py     # Controlled synthetic fault injection tests
├── test_anomaly_intensity.py       # Escalating disturbance intensity tests
├── inspect_holdout_anomalies.py    # Holdout anomaly window inspection
├── inspect_anomaly_event.py        # High-resolution anomaly episode trace generator
├── verify_ticket_photo.py          # Ticket photo path verification script
├── requirements.txt                # Python package dependencies
└── README.md
```

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/NanaIsTalentless/elevator-predictive-maintenance-system.git
cd elevator-predictive-maintenance-system

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

On Windows, you can also run `app.bat` (Command Prompt) or `.\run.ps1` (PowerShell).

SQLite (`database/maintenance.db`) and `uploads/inspection_photos/` are initialized automatically on first launch.

### Demo Credentials

| Role | Username | Password |
| :--- | :--- | :--- |
| **Technician** | `technician` | `tech123` |
| **Resident** | `resident` | `res123` |

*(You can also use the 1-click demo login buttons directly on the sign-in screen.)*

---

## Optional: Re-running the ML Pipeline & Tests

To regenerate features, retrain the model, or run evaluation scripts:

```bash
python clean_dataset.py
python prepare_features.py
python train_model.py
python test_model_sensitivity.py
python test_synthetic_anomalies.py
python test_anomaly_intensity.py
```

---

## Limitations & Future Enhancements

- **No Verified Failure Labels:** Anomalies reflect statistical deviations rather than confirmed mechanical faults; supervised metrics (accuracy/precision/recall) are intentionally omitted.
- **Offline Simulation:** Replays historical public sensor logs rather than streaming live telemetry (e.g., via MQTT/REST).
- **Documentary Image Storage:** Uploaded photographs are stored on disk with SQLite URI references for human inspection rather than automated Computer Vision defect classification.

---

## References

- C. Axenie and S. Bortoli, *"Predictive Maintenance Dataset,"* Huawei Munich Research Center, Zenodo, Version 1.0.0, Feb. 2020. [DOI: 10.5281/zenodo.3653909](https://doi.org/10.5281/zenodo.3653909)
- F. T. Liu, K. M. Ting, and Z.-H. Zhou, *"Isolation Forest,"* IEEE International Conference on Data Mining (ICDM), 2008.
