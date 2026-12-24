from pathlib import Path
from io import BytesIO
from uuid import uuid4

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image

from src.anomaly_detector import ElevatorAnomalyDetector
from src.ticket_manager import (
    initialize_database,
    create_ticket,
    get_all_tickets,
    get_ticket_by_id,
    get_ticket_for_window,
    update_ticket,
    update_ticket_photo,
    VALID_STATUSES,
    create_resident_report,
    get_all_resident_reports,
    get_resident_reports_by_user,
    update_resident_report,
    delete_resident_report,
    RESIDENT_REPORT_STATUSES
)
from src.auth_manager import (
    initialize_auth_database,
    authenticate_user,
    get_user,
    DEFAULT_USERS
)


# =========================================================
# 1. APPLICATION CONFIGURATION & PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads" / "inspection_photos"

FEATURE_FILE = DATA_DIR / "elevator_window_features.csv"
CLEAN_FILE = DATA_DIR / "elevator_dataset_cleaned.csv"
MODEL_FILE = MODEL_DIR / "elevator_isolation_forest.joblib"

SAMPLE_RATE = 4
ELEVATOR_ID = "ELV-01"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. STREAMLIT PAGE CONFIGURATION & STYLING
# =========================================================

st.set_page_config(
    page_title="Elevator Predictive Maintenance & Management",
    page_icon="🛗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}

/* Modern Header & Titles */
.main-title {
    font-size: 32px !important;
    font-weight: 800 !important;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin-bottom: 4px;
    line-height: 1.25;
}

.subtitle {
    color: #64748B;
    font-size: 15px !important;
    font-weight: 400;
    margin-bottom: 20px;
}

/* Modern Card Container */
.custom-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 20px;
    box-shadow: 0 4px 18px -2px rgba(15, 23, 42, 0.04);
}

.card-title {
    font-size: 18px;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 12px;
}

/* Role Badges */
.user-badge-technician {
    display: inline-flex;
    align-items: center;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1D4ED8;
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 13px;
    font-weight: 600;
}

.user-badge-resident {
    display: inline-flex;
    align-items: center;
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    color: #15803D;
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 13px;
    font-weight: 600;
}

/* Status Indicator Pill */
.status-pill-ok {
    display: inline-block;
    background-color: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 13px;
}

.status-pill-alert {
    display: inline-block;
    background-color: #FEF3C7;
    color: #B45309;
    border: 1px solid #FDE68A;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 13px;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 18px 22px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}

[data-testid="stMetricLabel"] {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #64748B !important;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

[data-testid="stMetricValue"] {
    font-size: 28px !important;
    font-weight: 800;
    color: #0F172A !important;
}

/* Tabs */
[data-testid="stTabs"] button {
    font-size: 15px !important;
    font-weight: 600;
    padding: 10px 18px;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: #2563EB !important;
    border-bottom: 2px solid #2563EB !important;
}

/* Buttons */
[data-testid="stButton"] button {
    border-radius: 8px;
    font-weight: 600;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #F1F5F9;
    border-right: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. RESOURCE LOADERS & INITIALIZATION
# =========================================================

@st.cache_resource
def load_detector():
    return ElevatorAnomalyDetector(MODEL_FILE)

@st.cache_data
def load_features():
    return pd.read_csv(FEATURE_FILE)

@st.cache_data
def load_sensor_data():
    return pd.read_csv(CLEAN_FILE)

@st.cache_data
def load_all_predictions():
    det = load_detector()
    feat = load_features()
    X = feat[det.feature_columns]
    scores = -det.model.score_samples(X)
    predictions = np.where(
        scores > det.threshold,
        "ANOMALY_CANDIDATE",
        "WITHIN_REFERENCE_RANGE"
    )
    results = feat.copy()
    results["anomaly_score"] = scores
    results["prediction"] = predictions
    return results

@st.cache_data
def get_anomaly_episodes(predictions_df, max_gap_seconds=10.0):
    anomaly_windows = predictions_df[predictions_df["prediction"] == "ANOMALY_CANDIDATE"].copy()
    if anomaly_windows.empty:
        return pd.DataFrame()

    episodes = []
    current_episode = []

    for _, row in anomaly_windows.iterrows():
        if not current_episode:
            current_episode.append(row)
        else:
            prev_start = current_episode[-1]["start_time_seconds"]
            prev_end = prev_start + 5.0
            curr_start = row["start_time_seconds"]
            if (curr_start - prev_end) <= max_gap_seconds:
                current_episode.append(row)
            else:
                episodes.append(current_episode)
                current_episode = [row]
    if current_episode:
        episodes.append(current_episode)

    summary = []
    for idx, ep in enumerate(episodes, start=1):
        summary.append({
            "Episode": f"EVT-{idx:04d}",
            "First Window": int(ep[0]["window_id"]),
            "Last Window": int(ep[-1]["window_id"]),
            "Flagged Windows": len(ep),
            "Elapsed Time Range": f"{ep[0]['start_time_seconds']:.2f}s – {ep[-1]['start_time_seconds'] + 5.0:.2f}s",
            "Peak Anomaly Score": f"{max(r['anomaly_score'] for r in ep):.5f}"
        })
    return pd.DataFrame(summary)

# Verify required files
required_files = [FEATURE_FILE, CLEAN_FILE, MODEL_FILE]
missing_files = [str(p) for p in required_files if not p.exists()]
if missing_files:
    st.error("Required project files are missing:")
    for f in missing_files:
        st.write(f)
    st.stop()

# Initialize databases
initialize_database()
initialize_auth_database()

try:
    detector = load_detector()
    features = load_features()
    sensor_data = load_sensor_data()
    all_predictions = load_all_predictions()
except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()


# =========================================================
# 4. AUTHENTICATION & SESSION STATE MANAGEMENT
# =========================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.username = None
    st.session_state.user_role = None
    st.session_state.full_name = None
    st.session_state.apartment_no = None

if "window_index" not in st.session_state:
    st.session_state.window_index = 0


def login_user(username, password):
    user = authenticate_user(username, password)
    if user:
        st.session_state.authenticated = True
        st.session_state.username = user["username"]
        st.session_state.user_role = user["role"]
        st.session_state.full_name = user["full_name"]
        st.session_state.apartment_no = user["apartment_no"]
        return True
    return False


def logout_user():
    st.session_state.authenticated = False
    st.session_state.username = None
    st.session_state.user_role = None
    st.session_state.full_name = None
    st.session_state.apartment_no = None
    st.rerun()


# =========================================================
# 5. LOGIN SCREEN (RENDERED WHEN NOT AUTHENTICATED)
# =========================================================

if not st.session_state.authenticated:

    st.markdown("""
        <div style="text-align: center; margin-top: 25px; margin-bottom: 25px;">
            <div style="font-size: 54px; margin-bottom: 6px;">🛗</div>
            <div class="main-title">Elevator Maintenance & Residential Access System</div>
            <div class="subtitle">AI-Driven Anomaly Detection & Incident Management Portal</div>
        </div>
    """, unsafe_allow_html=True)

    auth_col1, auth_col2, auth_col3 = st.columns([1, 2, 1])

    with auth_col2:

        with st.container():
            st.markdown("""
                <div class="custom-card">
                    <div class="card-title" style="text-align: center; margin-bottom: 20px;">
                        🔐 Sign In to Your Portal
                    </div>
            """, unsafe_allow_html=True)

            with st.form("login_form"):
                login_username = st.text_input("Username", placeholder="e.g. technician or resident")
                login_password = st.text_input("Password", type="password", placeholder="Enter your password")
                submit_login = st.form_submit_button("Sign In", type="primary", use_container_width=True)

                if submit_login:
                    if login_user(login_username, login_password):
                        st.success(f"Welcome, {st.session_state.full_name}!")
                        st.rerun()
                    else:
                        st.error("Invalid credentials. Please verify your username and password.")

            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("""
            <div style="text-align: center; margin: 15px 0 10px 0; color: #64748B; font-weight: 600; font-size: 13px;">
                — OR USE 1-CLICK DEMO LOGIN (FOR VIVA DEMONSTRATION) —
            </div>
        """, unsafe_allow_html=True)

        demo_col1, demo_col2 = st.columns(2)

        with demo_col1:
            if st.button("🛠️ Login as Technician", use_container_width=True, help="Full ML telemetry, Isolation Forest monitoring, ticket dispatch"):
                login_user("technician", "tech123")
                st.rerun()

        with demo_col2:
            if st.button("🏢 Login as Resident (Apt 402)", use_container_width=True, help="Resident health check, report noise/door issues, photo evidence"):
                login_user("resident", "res123")
                st.rerun()

        st.divider()

        st.markdown("""
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-top: 10px;">
                <div style="background: #FFFFFF; border: 1px solid #E2E8F0; padding: 14px; border-radius: 10px;">
                    <strong style="color: #1D4ED8;">🛠️ Facility Technician Portal</strong>
                    <ul style="font-size: 13px; color: #475569; margin: 6px 0 0 0; padding-left: 18px;">
                        <li>Real-time sensor telemetry replay (4 Hz)</li>
                        <li>Unsupervised Isolation Forest (21 features)</li>
                        <li>Threshold tuning & anomaly episode triage</li>
                        <li>Work-order dispatch & evidence logging</li>
                    </ul>
                </div>
                <div style="background: #FFFFFF; border: 1px solid #E2E8F0; padding: 14px; border-radius: 10px;">
                    <strong style="color: #15803D;">🏢 Resident Service Portal</strong>
                    <ul style="font-size: 13px; color: #475569; margin: 6px 0 0 0; padding-left: 18px;">
                        <li>Live elevator operational health indicator</li>
                        <li>Report door squeaks, vibration & leveling</li>
                        <li>Upload smartphone defect photos</li>
                        <li>Track maintenance ticket progress live</li>
                    </ul>
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.stop()


# =========================================================
# 6. AUTHENTICATED HEADER & NAVBAR
# =========================================================

header_col1, header_col2 = st.columns([3, 1])

with header_col1:
    st.markdown("""
        <div class="main-title">🛗 Elevator Maintenance & Management System</div>
        <div class="subtitle">AI-Driven Anomaly Detection & Facility Incident Management</div>
    """, unsafe_allow_html=True)

with header_col2:
    badge_class = "user-badge-technician" if st.session_state.user_role == "technician" else "user-badge-resident"
    icon = "🛠️" if st.session_state.user_role == "technician" else "🏢"
    role_label = "Chief Maintenance Engineer" if st.session_state.user_role == "technician" else f"Resident ({st.session_state.apartment_no})"

    st.markdown(f"""
        <div style="text-align: right; margin-bottom: 8px;">
            <span class="{badge_class}">
                {icon} {st.session_state.full_name} &nbsp;|&nbsp; {role_label}
            </span>
        </div>
    """, unsafe_allow_html=True)

    if st.button("Log Out", key="logout_btn", use_container_width=True):
        logout_user()

st.divider()


# =========================================================
# 7. RESIDENT PORTAL VIEW
# =========================================================

if st.session_state.user_role == "resident":

    # Sidebar for Resident
    st.sidebar.title("Resident Service")
    st.sidebar.markdown(f"**Logged in as:**\n{st.session_state.full_name}")
    st.sidebar.caption(f"Apartment: {st.session_state.apartment_no}")
    st.sidebar.divider()
    st.sidebar.info("Building: Tower B - West Wing\nMonitored Unit: Elevator ELV-01")

    # Fetch active maintenance tickets to determine building elevator status
    all_tickets = get_all_tickets()
    open_tech_tickets = [t for t in all_tickets if t["status"] != "Resolved"]
    resident_reports = get_resident_reports_by_user(st.session_state.username)

    # Status Banner
    if open_tech_tickets:
        st.markdown(f"""
            <div class="custom-card" style="border-left: 6px solid #F59E0B; background-color: #FFFDF5;">
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <div>
                        <span class="status-pill-alert">⚠️ MAINTENANCE NOTICE</span>
                        <h3 style="margin: 8px 0 4px 0; color: #B45309;">Elevator ELV-01: Scheduled Inspection in Progress</h3>
                        <p style="margin: 0; color: #78350F; font-size: 14px;">
                            Our diagnostic sensors flagged an operational variation. Technicians are actively inspecting the door mechanism. Service may be momentarily paused.
                        </p>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="custom-card" style="border-left: 6px solid #10B981; background-color: #F0FDF4;">
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <div>
                        <span class="status-pill-ok">🟢 ALL SYSTEMS OPERATIONAL</span>
                        <h3 style="margin: 8px 0 4px 0; color: #065F46;">Elevator ELV-01: Running Smoothly</h3>
                        <p style="margin: 0; color: #047857; font-size: 14px;">
                            Continuous sensor monitoring indicates normal vibration, ball-bearing health, and door-cycle movement.
                        </p>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    res_tab_report, res_tab_history, res_tab_safety = st.tabs([
        "📝 Report an Issue",
        "📋 My Maintenance Requests",
        "🛡️ Safety Guidelines"
    ])

    with res_tab_report:
        st.subheader("Report an Elevator Issue")
        st.write("Notice a rattling door, jerking movement, or misalignment? Submit a report directly to the facilities team.")

        with st.form("resident_complaint_form"):
            col_eq, col_cat, col_sev = st.columns(3)
            with col_eq:
                report_elevator = st.selectbox("Elevator Unit", [ELEVATOR_ID, "ELV-02 (Service Elevator)"])
            with col_cat:
                category = st.selectbox("Problem Category", [
                    "Door Not Closing / Jamming",
                    "Excessive Vibration / Shaking",
                    "Grinding / Screeching Noise",
                    "Leveling Misalignment (Step Hazard)",
                    "Floor Buttons / Display Malfunction",
                    "Lighting / Ventilation",
                    "Other Condition"
                ])
            with col_sev:
                severity = st.selectbox("Severity Level", [
                    "Normal (Convenience issue)",
                    "Urgent (Noticeable discomfort/noise)",
                    "Emergency (Door stuck / Safety risk)"
                ])

            description = st.text_area(
                "Detailed Description",
                placeholder="Describe what happened: e.g. The door stuttered twice before closing on Floor 4, with loud scraping."
            )

            photo_file = st.file_uploader(
                "Upload a photo of the issue (optional)",
                type=["png", "jpg", "jpeg", "webp"],
                help="Smartphone photos help technicians identify damaged rollers, debris in track, or misalignment."
            )

            submit_report = st.form_submit_button("Submit Maintenance Report", type="primary", use_container_width=True)

            if submit_report:
                if not description.strip():
                    st.error("Please provide a brief description of the issue.")
                else:
                    saved_photo_path = ""
                    if photo_file:
                        try:
                            img = Image.open(BytesIO(photo_file.getvalue()))
                            ext = ".jpg" if img.format == "JPEG" else ".png"
                            saved_name = f"resident_{uuid4().hex[:8]}{ext}"
                            dest = UPLOAD_DIR / saved_name
                            if img.format == "JPEG":
                                img = img.convert("RGB")
                            img.save(dest)
                            saved_photo_path = str(dest)
                        except Exception as e:
                            st.warning(f"Could not save photo: {e}")

                    rep_id, rep_code = create_resident_report(
                        elevator_id=report_elevator,
                        resident_username=st.session_state.username,
                        resident_name=st.session_state.full_name,
                        apartment_no=st.session_state.apartment_no,
                        issue_category=category,
                        severity=severity,
                        description=description,
                        photo_path=saved_photo_path
                    )
                    st.success(f"Ticket **{rep_code}** created successfully! Our technicians have been notified.")
                    st.rerun()

    with res_tab_history:
        st.subheader("Your Submitted Maintenance Requests")
        if not resident_reports:
            st.info("You have not submitted any maintenance reports yet.")
        else:
            rep_df = pd.DataFrame(resident_reports)
            display_cols = ["report_code", "elevator_id", "issue_category", "severity", "status", "created_at"]
            st.dataframe(rep_df[display_cols], use_container_width=True, hide_index=True)

            st.divider()
            st.write("#### View Report Status & Technician Feedback")
            report_map = {r["report_code"]: r for r in resident_reports}
            chosen_code = st.selectbox("Select Report to Inspect", list(report_map.keys()))
            chosen_rep = report_map[chosen_code]

            col_r1, col_r2 = st.columns(2)
            with col_r1:
                st.markdown(f"**Report Code:** `{chosen_rep['report_code']}`")
                st.markdown(f"**Status:** `{chosen_rep['status']}`")
                st.markdown(f"**Category:** {chosen_rep['issue_category']}")
                st.markdown(f"**Severity:** {chosen_rep['severity']}")
                st.markdown(f"**Your Note:** {chosen_rep['description']}")
            with col_r2:
                notes = chosen_rep["technician_notes"] if chosen_rep["technician_notes"] else "No technician updates logged yet."
                st.markdown(f"**Technician Inspection Notes:**")
                st.info(notes)
                if chosen_rep["photo_path"] and Path(chosen_rep["photo_path"]).exists():
                    st.image(chosen_rep["photo_path"], caption="Your Uploaded Photo", width=300)

            st.divider()
            with st.expander("🗑️ Withdraw / Delete this Request", expanded=False):
                st.warning("Withdrawing this request will remove the ticket from the facility maintenance queue and permanently delete any attached photograph from disk.")
                if st.button(f"Confirm & Delete Request {chosen_rep['report_code']}", type="primary", key="del_req_btn"):
                    success = delete_resident_report(chosen_rep["id"], resident_username=st.session_state.username)
                    if success:
                        st.success(f"Request {chosen_rep['report_code']} and attached photo have been permanently deleted.")
                        st.rerun()
                    else:
                        st.error("Failed to delete request or permission denied.")

    with res_tab_safety:
        st.subheader("Elevator Safety Guidelines for Residents")
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown("""
                <div class="custom-card">
                    <h4>🚪 Do Not Force Doors</h4>
                    <p style="font-size: 13px; color: #475569;">
                        Never pry doors open or place objects in the track. The doors rely on optical & micro-switch alignment sensors; forcing them creates mechanical anomalies.
                    </p>
                </div>
            """, unsafe_allow_html=True)
        with g2:
            st.markdown("""
                <div class="custom-card">
                    <h4>⚖️ Mind the Load Limit</h4>
                    <p style="font-size: 13px; color: #475569;">
                        Adhere to the 8-passenger / 680 kg capacity limit. Excessive cab payload increases motor current strain and bearing vibration.
                    </p>
                </div>
            """, unsafe_allow_html=True)
        with g3:
            st.markdown("""
                <div class="custom-card">
                    <h4>🚨 In Case of Stoppage</h4>
                    <p style="font-size: 13px; color: #475569;">
                        If the elevator stops between floors, press the yellow ALARM bell for 3 seconds. The cabin is fully ventilated and equipped with safety brakes.
                    </p>
                </div>
            """, unsafe_allow_html=True)

    st.stop()


# =========================================================
# 8. TECHNICIAN / ENGINEERING PORTAL VIEW
# =========================================================

# Global Ticket and Prediction Counts
all_tickets = get_all_tickets()
all_res_reports = get_all_resident_reports()
total_windows = len(all_predictions)
total_candidates = int((all_predictions["prediction"] == "ANOMALY_CANDIDATE").sum())
open_tickets = sum(ticket["status"] != "Resolved" for ticket in all_tickets)
resolved_tickets = sum(ticket["status"] == "Resolved" for ticket in all_tickets)
open_res_reports = sum(r["status"] != "Resolved" for r in all_res_reports)

# Sidebar Controls for Technician
st.sidebar.title("Elevator Telemetry")
st.sidebar.caption("Facility Engineering & AI Diagnostic Suite")
st.sidebar.divider()

st.sidebar.markdown("### Equipment Selection")
st.sidebar.selectbox("Monitored Unit", [ELEVATOR_ID], key="elevator_selection")

st.sidebar.divider()
st.sidebar.markdown("### Dataset Replay Controls")

def previous_window():
    st.session_state.window_index = max(0, st.session_state.window_index - 1)

def next_window():
    st.session_state.window_index = min(len(features) - 1, st.session_state.window_index + 1)

col_prev, col_nxt = st.sidebar.columns(2)
with col_prev:
    st.button("← Previous", on_click=previous_window, use_container_width=True, disabled=st.session_state.window_index == 0)
with col_nxt:
    st.button("Next →", on_click=next_window, use_container_width=True, disabled=st.session_state.window_index >= len(features) - 1)

window_index = st.sidebar.slider(
    "Observation Window",
    min_value=0,
    max_value=len(features) - 1,
    key="window_index"
)
st.sidebar.caption("Each step represents a 5-second observation window (20 sensor readings at 4 Hz).")

st.sidebar.divider()
st.sidebar.markdown("### Model Diagnostics")
st.sidebar.success("Isolation Forest Model: Loaded")
st.sidebar.info("Decision Threshold: -offset_ applied")
st.sidebar.caption("Mode: Offline sensor dataset replay")


# Calculate Current Window Diagnostics
selected_row = features.iloc[window_index]
window_id = int(selected_row["window_id"])
start_row = int(selected_row["start_row"])
end_row = int(selected_row["end_row"])
start_time = float(selected_row["start_time_seconds"])

feature_values = selected_row[detector.feature_columns].to_dict()
result = detector.predict_features(feature_values)
anomaly_score = result["anomaly_score"]
threshold = detector.threshold
is_anomaly = result["is_anomaly"]

current_ticket = get_ticket_for_window(ELEVATOR_ID, window_id)


# Application Tabs (Full 5 Tabs matching Report!)
overview_tab, monitoring_tab, tickets_tab, evidence_tab, model_tab = st.tabs([
    "📊 Overview",
    "📈 Sensor Monitoring",
    "🛠️ Maintenance Center",
    "📷 Inspection Evidence",
    "🧠 Model & Dataset Specifications"
])


# =========================================================
# TAB 1: SYSTEM OVERVIEW
# =========================================================
with overview_tab:
    st.subheader("System Health & Diagnostic Overview")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Windows Analysed", f"{total_windows:,}")
    with m2:
        st.metric("Anomaly Candidates", f"{total_candidates:,}")
    with m3:
        st.metric("Active ML Tickets", open_tickets)
    with m4:
        st.metric("Resident Complaints", open_res_reports)

    st.divider()

    st.subheader("Selected Window Status")
    if is_anomaly:
        st.warning(
            f"⚠️ ANOMALY CANDIDATE DETECTED in Window #{window_id} (Elapsed: {start_time:.2f}s). "
            f"Sensor metrics exceed reference thresholds. Technician review advised."
        )
    else:
        st.success(
            f"✅ Normal baseline operating patterns in Window #{window_id} (Elapsed: {start_time:.2f}s). "
            f"Sensor readings lie within learned reference distribution."
        )

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.metric("Elevator Unit", ELEVATOR_ID)
    with sc2:
        st.metric("Anomaly Score", f"{anomaly_score:.5f}")
    with sc3:
        st.metric("Decision Threshold", f"{threshold:.5f}")

    st.divider()
    st.subheader("Time-Series Anomaly Score Distribution")

    normal_points = all_predictions[all_predictions["prediction"] == "WITHIN_REFERENCE_RANGE"]
    anomaly_points = all_predictions[all_predictions["prediction"] == "ANOMALY_CANDIDATE"]

    score_chart = go.Figure()
    score_chart.add_trace(go.Scatter(
        x=normal_points["start_time_seconds"],
        y=normal_points["anomaly_score"],
        mode="markers",
        name="Within Reference Range",
        marker=dict(size=4, color="#3B82F6", opacity=0.6)
    ))
    score_chart.add_trace(go.Scatter(
        x=anomaly_points["start_time_seconds"],
        y=anomaly_points["anomaly_score"],
        mode="markers",
        name="Anomaly Candidates",
        marker=dict(size=7, color="#EF4444", symbol="x")
    ))
    score_chart.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text="Decision Threshold (3% Contamination)"
    )
    score_chart.update_layout(
        height=420,
        template="plotly_white",
        xaxis_title="Elapsed Time (seconds)",
        yaxis_title="Anomaly Score (-score_samples)",
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(score_chart, use_container_width=True)
    st.caption("Scatter plot represents model scores across the entire observation sequence. Red markers denote points exceeding the threshold.")

    st.divider()
    st.subheader("Detected Anomaly Episodes (Consolidated)")
    st.write("Candidate windows separated by a maximum gap of 10 seconds are grouped into continuous operational episodes to eliminate redundant alerts.")

    episodes_df = get_anomaly_episodes(all_predictions)
    if not episodes_df.empty:
        st.dataframe(episodes_df, use_container_width=True, hide_index=True)
    else:
        st.info("No anomaly episodes detected in current sequence.")


# =========================================================
# TAB 2: SENSOR MONITORING & REPLAY
# =========================================================
with monitoring_tab:
    st.subheader("Multi-Channel Sensor Telemetry")
    st.write("Detailed 4 Hz readings across ball-bearing, humidity, and vibration sensors for the selected 5-second window.")

    col_w1, col_w2, col_w3 = st.columns(3)
    with col_w1:
        st.metric("Window ID", window_id)
    with col_w2:
        st.metric("Elapsed Time", f"{start_time:.2f} s")
    with col_w3:
        st.metric("Window Duration", "5 seconds (20 readings)")

    current_window = sensor_data.iloc[start_row:end_row + 1].copy()
    elapsed = np.arange(start_row, end_row + 1) / SAMPLE_RATE

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=["Ball-bearing Sensor (Operating Behavior)", "Humidity Sensor (% RH)", "Vibration Sensor (Mechanical Oscillations)"],
        vertical_spacing=0.09
    )

    sensors = [("ball-bearing", "#2563EB"), ("humidity", "#059669"), ("vibration", "#D97706")]
    for r_idx, (sensor, color) in enumerate(sensors, start=1):
        fig.add_trace(go.Scatter(
            x=elapsed,
            y=current_window[sensor],
            mode="lines+markers",
            name=sensor,
            line=dict(color=color, width=2),
            marker=dict(size=4)
        ), row=r_idx, col=1)

    fig.update_layout(height=600, template="plotly_white", showlegend=False, hovermode="x unified")
    fig.update_xaxes(title_text="Elapsed time (seconds)", row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Automated Anomaly Action")

    if is_anomaly:
        st.warning("⚠️ This window has been flagged as an Anomaly Candidate.")
        if current_ticket:
            st.info(f"A maintenance ticket has already been logged for this window: **{current_ticket['ticket_code']}** (Status: {current_ticket['status']})")
        else:
            if st.button("Generate Maintenance Ticket for this Window", type="primary", use_container_width=True):
                t_id, created = create_ticket(
                    elevator_id=ELEVATOR_ID,
                    window_id=window_id,
                    start_time_seconds=start_time,
                    anomaly_score=anomaly_score,
                    threshold=threshold,
                    description=f"Automated alert: Sensor anomaly flagged by Isolation Forest at elapsed time {start_time:.2f}s."
                )
                if created:
                    st.success(f"Ticket ELV-{t_id:05d} generated!")
                st.rerun()
    else:
        st.info("Window is operating within reference parameters. No maintenance action required.")


# =========================================================
# TAB 3: MAINTENANCE CENTER
# =========================================================
with tickets_tab:
    st.subheader("Maintenance Incident & Work Order Management")

    ticket_subtab_ml, ticket_subtab_resident = st.tabs([
        "🤖 Automated Sensor Tickets (Isolation Forest)",
        "🏢 Resident Submitted Complaints"
    ])

    with ticket_subtab_ml:
        tickets = get_all_tickets()
        if not tickets:
            st.info("No sensor anomaly tickets logged yet.")
        else:
            ticket_df = pd.DataFrame(tickets)
            disp_cols = ["ticket_code", "elevator_id", "window_id", "anomaly_score", "status", "technician_notes", "created_at"]
            st.dataframe(ticket_df[disp_cols], use_container_width=True, hide_index=True)

            st.divider()
            st.write("#### Update Work Order")
            t_map = {t["ticket_code"]: t["id"] for t in tickets}
            chosen_code = st.selectbox("Select Maintenance Ticket", list(t_map.keys()))
            selected_ticket = get_ticket_by_id(t_map[chosen_code])

            if selected_ticket:
                with st.form("ml_ticket_update_form"):
                    col_t1, col_t2 = st.columns(2)
                    with col_t1:
                        st.write(f"**Elevator:** {selected_ticket['elevator_id']}")
                        st.write(f"**Window ID:** {selected_ticket['window_id']}")
                        st.write(f"**Anomaly Score:** {selected_ticket['anomaly_score']:.6f}")
                    with col_t2:
                        stat_idx = VALID_STATUSES.index(selected_ticket["status"]) if selected_ticket["status"] in VALID_STATUSES else 0
                        new_stat = st.selectbox("Status", VALID_STATUSES, index=stat_idx)

                    tech_notes = st.text_area(
                        "Technician Diagnostic Findings & Action Taken",
                        value=selected_ticket["technician_notes"] or "",
                        placeholder="e.g. Inspected door guide shoes; lubricated ball-bearings; vibration resolved."
                    )
                    save_ml_ticket = st.form_submit_button("Save Updates", type="primary", use_container_width=True)
                    if save_ml_ticket:
                        update_ticket(selected_ticket["id"], new_stat, tech_notes)
                        st.success("Ticket updated successfully!")
                        st.rerun()

    with ticket_subtab_resident:
        res_reports = get_all_resident_reports()
        if not res_reports:
            st.info("No resident complaints currently logged.")
        else:
            st.write("#### 🔍 Search & Filter Complaints")
            s_col1, s_col2, s_col3 = st.columns([2, 1, 1])
            with s_col1:
                search_query = st.text_input("Search Complaints", placeholder="Type name, apartment, code, or keyword...", key="tech_search_input")
            with s_col2:
                status_filter = st.selectbox("Status Filter", ["All"] + RESIDENT_REPORT_STATUSES, key="tech_stat_filter")
            with s_col3:
                severity_filter = st.selectbox("Severity Filter", ["All", "Normal", "Urgent", "Emergency"], key="tech_sev_filter")

            # Apply filtering
            filtered_reports = res_reports
            if search_query.strip():
                q = search_query.strip().lower()
                filtered_reports = [
                    r for r in filtered_reports
                    if q in str(r.get("resident_name", "")).lower()
                    or q in str(r.get("apartment_no", "")).lower()
                    or q in str(r.get("report_code", "")).lower()
                    or q in str(r.get("issue_category", "")).lower()
                    or q in str(r.get("description", "")).lower()
                ]

            if status_filter != "All":
                filtered_reports = [r for r in filtered_reports if r.get("status") == status_filter]

            if severity_filter != "All":
                filtered_reports = [r for r in filtered_reports if severity_filter.lower() in str(r.get("severity", "")).lower()]

            st.caption(f"Displaying {len(filtered_reports)} of {len(res_reports)} total resident reports.")

            if not filtered_reports:
                st.warning("No resident complaints match your current search/filter criteria.")
            else:
                res_df = pd.DataFrame(filtered_reports)
                disp_r_cols = ["report_code", "elevator_id", "resident_name", "apartment_no", "issue_category", "severity", "status", "created_at"]
                st.dataframe(res_df[disp_r_cols], use_container_width=True, hide_index=True)

                st.divider()
                st.write("#### Respond to Resident Complaint")
                r_map = {
                    f"{r['report_code']} — {r['resident_name']} ({r['apartment_no']}) [{r['issue_category']}]": r
                    for r in filtered_reports
                }
                sel_r_label = st.selectbox("Select Complaint to Review & Update", list(r_map.keys()))
                sel_rep = r_map[sel_r_label]

                with st.form("resident_report_update_form"):
                    col_rr1, col_rr2 = st.columns(2)
                    with col_rr1:
                        st.write(f"**Report Code:** `{sel_rep['report_code']}`")
                        st.write(f"**Resident:** {sel_rep['resident_name']} ({sel_rep['apartment_no']})")
                        st.write(f"**Category:** {sel_rep['issue_category']}")
                        st.write(f"**Severity:** {sel_rep['severity']}")
                        st.write(f"**Description:** {sel_rep['description']}")
                    with col_rr2:
                        curr_idx = RESIDENT_REPORT_STATUSES.index(sel_rep["status"]) if sel_rep["status"] in RESIDENT_REPORT_STATUSES else 0
                        new_r_status = st.selectbox("Action Status", RESIDENT_REPORT_STATUSES, index=curr_idx)

                    rep_tech_notes = st.text_area(
                        "Technician Response to Resident",
                        value=sel_rep["technician_notes"] or "",
                        placeholder="e.g. Inspected floor 4 landing door; cleared debris from sill."
                    )
                    if sel_rep["photo_path"] and Path(sel_rep["photo_path"]).exists():
                        st.image(sel_rep["photo_path"], caption="Resident Uploaded Photo", width=300)

                    save_rep = st.form_submit_button("Update Resident Ticket", type="primary", use_container_width=True)
                    if save_rep:
                        update_resident_report(sel_rep["id"], new_r_status, rep_tech_notes)
                        st.success("Resident complaint updated!")
                        st.rerun()


# =========================================================
# TAB 4: INSPECTION EVIDENCE
# =========================================================
with evidence_tab:
    st.subheader("Inspection Evidence & Physical Photo Storage")
    st.write("Attach photographic evidence from physical site inspections to support maintenance auditing.")

    tickets = get_all_tickets()
    if not tickets:
        st.info("Generate at least one maintenance ticket before attaching photographic evidence.")
    else:
        t_opts = {t["ticket_code"]: t["id"] for t in tickets}
        sel_code = st.selectbox("Choose Maintenance Ticket", list(t_opts.keys()), key="evidence_ticket_sel")
        sel_ticket = get_ticket_by_id(t_opts[sel_code])

        if sel_ticket:
            st.write(f"**Ticket:** `{sel_ticket['ticket_code']}` &nbsp;|&nbsp; **Elevator:** `{sel_ticket['elevator_id']}` &nbsp;|&nbsp; **Status:** `{sel_ticket['status']}`")

            new_photo = st.file_uploader(
                "Upload Inspection Photograph",
                type=["png", "jpg", "jpeg", "webp"],
                help="Uploaded images are stored locally with sanitization."
            )

            if new_photo:
                try:
                    img = Image.open(BytesIO(new_photo.getvalue()))
                    st.image(img, caption="Photograph Preview", width=400)
                    if st.button("Save & Attach to Ticket", type="primary"):
                        ext = ".jpg" if img.format == "JPEG" else ".png"
                        fname = f"{sel_ticket['ticket_code']}_{uuid4().hex[:8]}{ext}"
                        dst = UPLOAD_DIR / fname
                        if img.format == "JPEG":
                            img = img.convert("RGB")
                        img.save(dst)
                        update_ticket_photo(sel_ticket["id"], dst)
                        st.success("Photo attached successfully!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Error handling photo: {e}")

            if sel_ticket["photo_path"]:
                p_path = Path(sel_ticket["photo_path"])
                if p_path.exists():
                    st.divider()
                    st.write("#### Attached Inspection Photograph")
                    st.image(str(p_path), width=500, caption=f"Evidence for {sel_ticket['ticket_code']}")
                else:
                    st.warning("Associated photo file was not found on disk.")


# =========================================================
# TAB 5: MODEL & DATASET SPECIFICATIONS
# =========================================================
with model_tab:
    st.subheader("Model Configuration & Dataset Specifications")
    st.write("Technical transparency sheet detailing feature engineering, hyperparameter tuning, and dataset constraints.")

    spec1, spec2, spec3, spec4 = st.columns(4)
    with spec1:
        st.metric("Algorithm", "Isolation Forest")
    with spec2:
        st.metric("Estimators (Trees)", "300")
    with spec3:
        st.metric("Features Extracted", "21 (7 per sensor)")
    with spec4:
        st.metric("Window Duration", "5 seconds (20 samples)")

    st.divider()

    st.markdown("""
        <div class="custom-card">
            <h4>Dataset Specifications</h4>
            <table style="width:100%; font-size:14px; border-collapse: collapse;">
                <tr style="border-bottom: 1px solid #E2E8F0; height: 32px;">
                    <td><strong>Data Source</strong></td>
                    <td>Huawei Munich Research Center (Zenodo repository by Axenie & Bortoli)</td>
                </tr>
                <tr style="border-bottom: 1px solid #E2E8F0; height: 32px;">
                    <td><strong>Sensor Channels</strong></td>
                    <td>Ball-bearing sensor, Environmental humidity, Vibration accelerometer</td>
                </tr>
                <tr style="border-bottom: 1px solid #E2E8F0; height: 32px;">
                    <td><strong>Sampling Frequency</strong></td>
                    <td>4 Hz (4 measurements per second)</td>
                </tr>
                <tr style="border-bottom: 1px solid #E2E8F0; height: 32px;">
                    <td><strong>Raw Observations</strong></td>
                    <td>112,001 rows</td>
                </tr>
                <tr style="border-bottom: 1px solid #E2E8F0; height: 32px;">
                    <td><strong>Usable Feature Windows</strong></td>
                    <td>5,062 non-overlapping windows (538 corrupted windows skipped)</td>
                </tr>
                <tr style="height: 32px;">
                    <td><strong>Configured Contamination</strong></td>
                    <td>3% (0.03) — Determines anomaly score threshold</td>
                </tr>
            </table>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="custom-card">
            <h4>Important Interpretations & System Limitations</h4>
            <ul style="font-size: 14px; color: #334155; line-height: 1.7;">
                <li><strong>Absence of Failure Ground Truth:</strong> The dataset contains operational elevator door readings without verified failure labels. Anomalies represent unusual statistical deviations, not confirmed mechanical breakdowns.</li>
                <li><strong>No Data Leakage from Interpolation:</strong> While 5,777 malformed entries were linearly interpolated for continuous time-series plotting, machine learning feature windows strictly excluded windows containing invalid measurements.</li>
                <li><strong>Offline Simulation:</strong> The prototype operates on historic dataset replay; it does not connect to live IoT hardware.</li>
                <li><strong>Documentary Image Evidence:</strong> Uploaded inspection photos serve as records for human technicians and are not classified by automated computer vision models.</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)


# =========================================================
# 9. FOOTER
# =========================================================

st.divider()
st.caption(
    "Elevator Predictive Maintenance & Management System | "
    "Summer Training Minor Project | Role-Based Access Prototype"
)
st.caption(
    "Model alerts indicate unusual sensor patterns and do not certify elevator safety or confirm mechanical failures."
)
