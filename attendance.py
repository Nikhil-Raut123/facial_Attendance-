import sqlite3
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATABASE_FILE = BASE_DIR / "database" / "attendance.db"


def mark_attendance(student_id, name):
    """
    Mark attendance for a student.
    A student can be marked only once per day.
    """

    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()

    now = datetime.now()

    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    # Check whether attendance already exists today
    cursor.execute("""
        SELECT id
        FROM attendance
        WHERE student_id = ?
        AND date = ?
    """, (student_id, current_date))

    existing_record = cursor.fetchone()

    if existing_record:

        connection.close()

        return {
            "success": False,
            "message": f"{name} is already marked present today."
        }

    # Insert new attendance
    cursor.execute("""
        INSERT INTO attendance
        (student_id, name, date, time)
        VALUES (?, ?, ?, ?)
    """, (
        student_id,
        name,
        current_date,
        current_time
    ))

    connection.commit()
    connection.close()

    return {
        "success": True,
        "message": f"Attendance marked for {name} at {current_time}."
    }


def get_all_attendance():

    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            student_id,
            name,
            date,
            time
        FROM attendance
        ORDER BY date DESC, time DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records


if __name__ == "__main__":

    print("Testing attendance module...")

    result = mark_attendance(
        "TEST001",
        "Test Student"
    )

    print(result["message"])

    print("\nAttendance records:")

    records = get_all_attendance()

    for record in records:
        print(record)