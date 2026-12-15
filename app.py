from datetime import datetime
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from attendance import get_all_attendance
from database import create_tables
from registration import get_all_students, register_student_with_data

# ==========================================
# DATABASE SETUP
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DATABASE_FILE = BASE_DIR / "database" / "attendance.db"

# Create database tables
create_tables()

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Facial Attendance System", page_icon="📷", layout="wide"
)

# ==========================================
# TITLE
# ==========================================
st.title("📷 Facial Recognition Attendance System")
st.write(
    "Deep Learning based student attendance system using InsightFace and SQLite."
)

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a page:", ["Dashboard", "Register Student", "Students", "Attendance"]
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def get_today_attendance():
    today = datetime.now().strftime("%Y-%m-%d")

    with sqlite3.connect(DATABASE_FILE) as connection:
        query = """
            SELECT 
                student_id, 
                name, 
                date, 
                time
            FROM attendance
            WHERE date = ?
            ORDER BY time DESC
        """
        dataframe = pd.read_sql_query(query, connection, params=[today])

    return dataframe


def get_attendance_dataframe():
    records = get_all_attendance()
    dataframe = pd.DataFrame(
        records, columns=["Student ID", "Name", "Date", "Time"]
    )
    return dataframe


# ==========================================
# DASHBOARD PAGE
# ==========================================
if page == "Dashboard":
    st.header("📊 Dashboard")

    students = get_all_students()
    today_attendance = get_today_attendance()

    total_students = len(students)
    today_present = len(today_attendance)

    if total_students > 0:
        attendance_percentage = (today_present / total_students) * 100
    else:
        attendance_percentage = 0.0

    # Metrics layout
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("👨‍🎓 Registered Students", total_students)

    with col2:
        st.metric("✅ Present Today", today_present)

    with col3:
        st.metric("📊 Today's Attendance", f"{attendance_percentage:.1f}%")

    st.divider()

    # Today's Attendance Section
    st.subheader("📋 Today's Attendance")

    if not today_attendance.empty:
        st.dataframe(
            today_attendance, use_container_width=True, hide_index=True
        )
    else:
        st.info("No attendance has been marked today.")

    st.success("Application is connected to the SQLite database.")

# ==========================================
# REGISTER STUDENT PAGE
# ==========================================
elif page == "Register Student":
    st.header("📝 Register New Student")
    st.write(
        "Register a new student using Deep Learning based facial recognition."
    )

    st.info(
        "The registration system captures 5 face samples and creates a "
        "512-dimensional Deep Learning face embedding."
    )

    st.subheader("👨‍🎓 Student Information")
    student_id = st.text_input("Student ID", placeholder="Example: 101")
    student_name = st.text_input("Student Name", placeholder="Example: Rahul Sharma")

    st.divider()

    st.subheader("📷 Face Registration")
    st.write(
        "After entering student information, click below to open the webcam sampler."
    )
    st.warning("The webcam registration will open in a separate window.")

    if st.button("📷 Start Face Registration", type="primary"):
        if not student_id.strip():
            st.error("❌ Please enter a Student ID.")
        elif not student_name.strip():
            st.error("❌ Please enter the Student Name.")
        else:
            st.info("📷 Starting webcam registration...")

            success = register_student_with_data(
                student_id.strip(), student_name.strip()
            )

            if success:
                st.success(
                    f"✅ {student_name.strip()} registered successfully!"
                )
                st.rerun()
            else:
                st.error("❌ Student registration failed.")

# ==========================================
# STUDENTS PAGE
# ==========================================
elif page == "Students":
    st.header("👨‍🎓 Registered Students")

    students = get_all_students()

    if students:
        dataframe = pd.DataFrame(students, columns=["Student ID", "Name"])
        st.dataframe(dataframe, use_container_width=True, hide_index=True)
    else:
        st.info("No students registered yet.")

# ==========================================
# ATTENDANCE PAGE
# ==========================================
elif page == "Attendance":
    st.header("📋 Attendance Records")

    dataframe = get_attendance_dataframe()

    if not dataframe.empty:
        col1, col2 = st.columns(2)

        with col1:
            available_dates = sorted(
                dataframe["Date"].unique(), reverse=True
            )
            selected_date = st.selectbox(
                "Select Date", ["All Dates"] + list(available_dates)
            )

        with col2:
            available_students = ["All Students"] + sorted(
                dataframe["Name"].unique()
            )
            selected_student = st.selectbox(
                "Select Student", available_students
            )

        # Apply Filters
        filtered_data = dataframe.copy()

        if selected_date != "All Dates":
            filtered_data = filtered_data[
                filtered_data["Date"] == selected_date
            ]

        if selected_student != "All Students":
            filtered_data = filtered_data[
                filtered_data["Name"] == selected_student
            ]

        # Display Table
        st.dataframe(
            filtered_data, use_container_width=True, hide_index=True
        )

        # CSV Export
        csv_data = filtered_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Attendance CSV",
            data=csv_data,
            file_name="attendance_report.csv",
            mime="text/csv",
        )
    else:
        st.info("No attendance records found.")

        