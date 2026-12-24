import sqlite3
from pathlib import Path


# ==================================================
# DATABASE CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATABASE_DIR = BASE_DIR / "database"

DATABASE_PATH = DATABASE_DIR / "maintenance.db"

DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VALID_STATUSES = [
    "Open",
    "Inspection Pending",
    "Under Maintenance",
    "Resolved"
]

RESIDENT_REPORT_STATUSES = [
    "Open",
    "Inspection Scheduled",
    "In Progress",
    "Resolved"
]


# ==================================================
# DATABASE CONNECTION
# ==================================================

def get_connection():

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# ==================================================
# INITIALIZE DATABASE
# ==================================================

def initialize_database():

    connection = get_connection()

    try:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS tickets (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                ticket_code TEXT UNIQUE,

                elevator_id TEXT NOT NULL,

                window_id INTEGER NOT NULL,

                start_time_seconds REAL,

                anomaly_score REAL NOT NULL,

                threshold REAL NOT NULL,

                prediction TEXT NOT NULL,

                status TEXT DEFAULT 'Open',

                description TEXT,

                technician_notes TEXT DEFAULT '',

                photo_path TEXT DEFAULT '',

                created_at TEXT DEFAULT CURRENT_TIMESTAMP,

                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,

                UNIQUE(elevator_id, window_id)

            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS resident_reports (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                report_code TEXT UNIQUE,

                elevator_id TEXT NOT NULL,

                resident_username TEXT NOT NULL,

                resident_name TEXT NOT NULL,

                apartment_no TEXT,

                issue_category TEXT NOT NULL,

                severity TEXT NOT NULL,

                description TEXT NOT NULL,

                photo_path TEXT DEFAULT '',

                status TEXT DEFAULT 'Open',

                technician_notes TEXT DEFAULT '',

                created_at TEXT DEFAULT CURRENT_TIMESTAMP,

                updated_at TEXT DEFAULT CURRENT_TIMESTAMP

            )
        """)

        connection.commit()

    finally:

        connection.close()


# ==================================================
# CREATE MAINTENANCE TICKET
# ==================================================

def create_ticket(
    elevator_id,
    window_id,
    start_time_seconds,
    anomaly_score,
    threshold,
    description
):

    connection = get_connection()

    try:

        existing = connection.execute(
            """
            SELECT id
            FROM tickets
            WHERE elevator_id = ?
            AND window_id = ?
            """,
            (elevator_id, window_id)
        ).fetchone()

        if existing:

            return existing["id"], False

        cursor = connection.execute(
            """
            INSERT INTO tickets (

                elevator_id,
                window_id,
                start_time_seconds,
                anomaly_score,
                threshold,
                prediction,
                status,
                description

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                elevator_id,
                window_id,
                start_time_seconds,
                anomaly_score,
                threshold,
                "ANOMALY_CANDIDATE",
                "Open",
                description
            )
        )

        ticket_id = cursor.lastrowid

        ticket_code = f"ELV-{ticket_id:05d}"

        connection.execute(
            """
            UPDATE tickets
            SET ticket_code = ?
            WHERE id = ?
            """,
            (ticket_code, ticket_id)
        )

        connection.commit()

        return ticket_id, True

    finally:

        connection.close()


# ==================================================
# GET TICKET BY ID
# ==================================================

def get_ticket_by_id(ticket_id):

    connection = get_connection()

    try:

        result = connection.execute(
            """
            SELECT *
            FROM tickets
            WHERE id = ?
            """,
            (ticket_id,)
        ).fetchone()

        return dict(result) if result else None

    finally:

        connection.close()


# ==================================================
# GET TICKET FOR ANOMALY WINDOW
# ==================================================

def get_ticket_for_window(elevator_id, window_id):

    connection = get_connection()

    try:

        result = connection.execute(
            """
            SELECT *
            FROM tickets
            WHERE elevator_id = ?
            AND window_id = ?
            """,
            (elevator_id, window_id)
        ).fetchone()

        return dict(result) if result else None

    finally:

        connection.close()


# ==================================================
# GET ALL TICKETS
# ==================================================

def get_all_tickets():

    connection = get_connection()

    try:

        results = connection.execute(
            """
            SELECT *
            FROM tickets
            ORDER BY id DESC
            """
        ).fetchall()

        return [dict(row) for row in results]

    finally:

        connection.close()


# ==================================================
# UPDATE TICKET STATUS AND NOTES
# ==================================================

def update_ticket(ticket_id, status, technician_notes):

    if status not in VALID_STATUSES:

        raise ValueError("Invalid ticket status.")

    connection = get_connection()

    try:

        connection.execute(
            """
            UPDATE tickets

            SET
                status = ?,
                technician_notes = ?,
                updated_at = CURRENT_TIMESTAMP

            WHERE id = ?
            """,
            (
                status,
                technician_notes,
                ticket_id
            )
        )

        connection.commit()

    finally:

        connection.close()


# ==================================================
# ATTACH INSPECTION PHOTO TO TICKET
# ==================================================

def update_ticket_photo(ticket_id, photo_path):

    connection = get_connection()

    try:

        connection.execute(
            """
            UPDATE tickets

            SET
                photo_path = ?,
                updated_at = CURRENT_TIMESTAMP

            WHERE id = ?
            """,
            (
                str(photo_path),
                ticket_id
            )
        )

        connection.commit()

    finally:

        connection.close()


# ==================================================
# RESIDENT REPORTS MANAGEMENT
# ==================================================

def create_resident_report(
    elevator_id,
    resident_username,
    resident_name,
    apartment_no,
    issue_category,
    severity,
    description,
    photo_path=""
):
    connection = get_connection()
    try:
        cursor = connection.execute(
            """
            INSERT INTO resident_reports (
                elevator_id,
                resident_username,
                resident_name,
                apartment_no,
                issue_category,
                severity,
                description,
                photo_path,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Open')
            """,
            (
                elevator_id,
                resident_username,
                resident_name,
                apartment_no,
                issue_category,
                severity,
                description,
                str(photo_path) if photo_path else ""
            )
        )
        report_id = cursor.lastrowid
        report_code = f"REP-{report_id:05d}"
        connection.execute(
            """
            UPDATE resident_reports
            SET report_code = ?
            WHERE id = ?
            """,
            (report_code, report_id)
        )
        connection.commit()
        return report_id, report_code
    finally:
        connection.close()


def get_all_resident_reports():
    connection = get_connection()
    try:
        results = connection.execute(
            """
            SELECT *
            FROM resident_reports
            ORDER BY id DESC
            """
        ).fetchall()
        return [dict(row) for row in results]
    finally:
        connection.close()


def get_resident_reports_by_user(resident_username):
    connection = get_connection()
    try:
        results = connection.execute(
            """
            SELECT *
            FROM resident_reports
            WHERE resident_username = ?
            ORDER BY id DESC
            """,
            (resident_username,)
        ).fetchall()
        return [dict(row) for row in results]
    finally:
        connection.close()


def update_resident_report(report_id, status, technician_notes):
    if status not in RESIDENT_REPORT_STATUSES:
        raise ValueError("Invalid report status.")
    connection = get_connection()
    try:
        connection.execute(
            """
            UPDATE resident_reports
            SET
                status = ?,
                technician_notes = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (status, technician_notes, report_id)
        )
        connection.commit()
    finally:
        connection.close()


def delete_resident_report(report_id, resident_username=None):
    """
    Deletes a resident report from the database and cleans up any attached
    photo file from local disk so files do not linger forever.
    """
    connection = get_connection()
    try:
        if resident_username:
            report = connection.execute(
                "SELECT * FROM resident_reports WHERE id = ? AND resident_username = ?",
                (report_id, resident_username)
            ).fetchone()
        else:
            report = connection.execute(
                "SELECT * FROM resident_reports WHERE id = ?",
                (report_id,)
            ).fetchone()

        if not report:
            return False

        # Remove image from disk if attached
        photo_path = report["photo_path"]
        if photo_path:
            p = Path(photo_path)
            if p.exists() and p.is_file():
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass

        if resident_username:
            connection.execute(
                "DELETE FROM resident_reports WHERE id = ? AND resident_username = ?",
                (report_id, resident_username)
            )
        else:
            connection.execute(
                "DELETE FROM resident_reports WHERE id = ?",
                (report_id,)
            )
        connection.commit()
        return True
    finally:
        connection.close()

