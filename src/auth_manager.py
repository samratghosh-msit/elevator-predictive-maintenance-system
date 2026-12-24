"""
Authentication and User Management Module
Supports role-based access for Technicians and Residents.
"""

import sqlite3
import hashlib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "maintenance.db"

DATABASE_DIR.mkdir(parents=True, exist_ok=True)

# Pre-configured demo accounts for summer training viva demonstration
DEFAULT_USERS = [
    {
        "username": "technician",
        "password": "tech123",
        "role": "technician",
        "full_name": "Alex Rivera",
        "apartment_no": "Facilities Maintenance HQ"
    },
    {
        "username": "resident",
        "password": "res123",
        "role": "resident",
        "full_name": "Sarah Jenkins",
        "apartment_no": "Apt 402 (Tower B)"
    }
]

def hash_password(password: str) -> str:
    """Hash password using SHA-256."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def initialize_auth_database():
    """Ensure users table exists and default accounts are populated."""
    connection = get_connection()
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                full_name TEXT NOT NULL,
                apartment_no TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.commit()

        # Seed demo users if they don't exist
        for user in DEFAULT_USERS:
            existing = connection.execute(
                "SELECT id FROM users WHERE username = ?",
                (user["username"],)
            ).fetchone()
            if not existing:
                connection.execute("""
                    INSERT INTO users (username, password_hash, role, full_name, apartment_no)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    user["username"],
                    hash_password(user["password"]),
                    user["role"],
                    user["full_name"],
                    user["apartment_no"]
                ))
        connection.commit()
    finally:
        connection.close()

def authenticate_user(username: str, password: str):
    """Authenticate a user. Returns user dictionary if valid, else None."""
    initialize_auth_database()
    connection = get_connection()
    try:
        hashed = hash_password(password)
        result = connection.execute(
            "SELECT * FROM users WHERE username = ? AND password_hash = ?",
            (username.strip(), hashed)
        ).fetchone()
        return dict(result) if result else None
    finally:
        connection.close()

def get_user(username: str):
    """Retrieve user details by username."""
    connection = get_connection()
    try:
        result = connection.execute(
            "SELECT id, username, role, full_name, apartment_no, created_at FROM users WHERE username = ?",
            (username.strip(),)
        ).fetchone()
        return dict(result) if result else None
    finally:
        connection.close()
