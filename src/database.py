import os
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd

DB_PATH = os.path.join("data", "attendance.db")


def get_connection():
    os.makedirs("data", exist_ok=True)
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                roll_no TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT NOT NULL,
                subject TEXT NOT NULL,
                date TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                UNIQUE(roll_no, subject, date),
                FOREIGN KEY(roll_no) REFERENCES students(roll_no)
            )
            """
        )


def add_student(roll_no: str, name: str, embedding: np.ndarray):
    emb_bytes = embedding.astype(np.float32).tobytes()
    with get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO students (roll_no, name, embedding) VALUES (?, ?, ?)",
            (roll_no, name, emb_bytes),
        )


def get_all_students():
    with get_connection() as conn:
        rows = conn.execute("SELECT roll_no, name, embedding FROM students").fetchall()
    return [(r[0], r[1], np.frombuffer(r[2], dtype=np.float32)) for r in rows]


def mark_attendance(roll_no: str, subject: str) -> bool:
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO attendance (roll_no, subject, date, timestamp) VALUES (?, ?, ?, ?)",
                (roll_no, subject, date_str, time_str),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def get_attendance_report(subject: str) -> pd.DataFrame:
    with get_connection() as conn:
        query = """
            SELECT a.roll_no AS Roll_No, s.name AS Name, a.subject AS Subject,
                   a.date AS Date, a.timestamp AS Time
            FROM attendance a
            JOIN students s ON a.roll_no = s.roll_no
            WHERE a.subject = ?
            ORDER BY a.date DESC, a.timestamp DESC
        """
        return pd.read_sql_query(query, conn, params=(subject,))


def get_attendance_summary(subject: str) -> pd.DataFrame:
    with get_connection() as conn:
        total_days_row = conn.execute(
            "SELECT COUNT(DISTINCT date) FROM attendance WHERE subject = ?",
            (subject,),
        ).fetchone()
        total_classes = total_days_row[0] if total_days_row and total_days_row[0] else 0

        query = """
            SELECT s.roll_no AS Roll_No, s.name AS Name,
                   COUNT(a.id) AS Classes_Attended
            FROM students s
            LEFT JOIN attendance a
                ON s.roll_no = a.roll_no AND a.subject = ?
            GROUP BY s.roll_no, s.name
            ORDER BY s.roll_no ASC
        """
        df = pd.read_sql_query(query, conn, params=(subject,))

    df["Total_Classes"] = total_classes
    if total_classes > 0:
        df["Attendance_%"] = ((df["Classes_Attended"] / total_classes) * 100).round(1)
        df["Status"] = df["Attendance_%"].apply(
            lambda pct: "Shortage (<75%)" if pct < 75.0 else "Eligible"
        )
    else:
        df["Attendance_%"] = 0.0
        df["Status"] = "No Classes Yet"
    return df
