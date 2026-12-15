import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np

from face_recognition import FaceRecognition

# Corrected special variable syntax
BASE_DIR = Path(__file__).resolve().parent

DATABASE_FILE = BASE_DIR / "database" / "attendance.db"
DATA_DIR = BASE_DIR / "data" / "students"


def get_all_students():
    """Return all registered students."""
    with sqlite3.connect(DATABASE_FILE) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT student_id, name
            FROM students
            ORDER BY student_id
        """
        )
        return cursor.fetchall()


def save_student(student_id, name, embedding):
    """Save student information and embedding."""
    embedding_data = np.asarray(embedding, dtype=np.float32).tobytes()

    with sqlite3.connect(DATABASE_FILE) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO students (student_id, name)
            VALUES (?, ?)
        """,
            (student_id, name),
        )

        cursor.execute(
            """
            INSERT OR REPLACE INTO face_embeddings (student_id, embedding)
            VALUES (?, ?)
        """,
            (student_id, embedding_data),
        )
        connection.commit()


def register_student_with_data(student_id, name):
    """Register a student using webcam.

    Returns:
        True  -> registration successful
        False -> registration failed
    """
    student_id = str(student_id).strip()
    name = str(name).strip()

    if not student_id or not name:
        print("❌ Student ID and Name are required.")
        return False

    student_folder = DATA_DIR / student_id
    student_folder.mkdir(parents=True, exist_ok=True)

    print("\n================================")
    print("      STUDENT REGISTRATION")
    print("================================")
    print("Student ID:", student_id)
    print("Name:", name)

    print("\nLoading Deep Learning face model...")
    face_system = FaceRecognition()

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("❌ Could not open webcam.")
        return False

    print("\n📷 Webcam started.")
    print("Automatic capture will take 5 samples.")
    print("Keep your face visible.")

    embeddings = []
    sample_number = 0
    total_samples = 5
    last_capture_time = time.time()
    window_name = "Student Registration"

    while sample_number < total_samples:
        success, frame = camera.read()

        if not success or frame is None:
            print("❌ Could not read webcam frame.")
            break

        faces = face_system.get_faces(frame)
        display_frame = frame.copy()

        # Draw face boxes
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw UI overlay
        cv2.putText(
            display_frame,
            f"Samples: {sample_number}/{total_samples}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            display_frame,
            "Keep face visible",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            display_frame,
            "Press Q to cancel",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        # Multi-face warning display check
        if len(faces) > 1:
            cv2.putText(
                display_frame,
                "Only ONE face should be visible",
                (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        # Display updated frame
        cv2.imshow(window_name, display_frame)

        # Capture sample logic
        if len(faces) == 1 and time.time() - last_capture_time >= 2:
            face = faces[0]
            embedding = face_system.get_embedding(face)
            embeddings.append(embedding)

            sample_number += 1
            image_path = student_folder / f"sample_{sample_number}.jpg"
            cv2.imwrite(str(image_path), frame)

            print(f"✅ Sample {sample_number}/{total_samples} captured.")
            last_capture_time = time.time()

        # Check keyboard inputs
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q"):
            print("\n❌ Registration cancelled.")
            camera.release()
            cv2.destroyAllWindows()
            return False

    camera.release()
    cv2.destroyAllWindows()

    if len(embeddings) != total_samples:
        print("❌ Registration failed: Missing samples.")
        return False

    # Calculate and normalize average embedding
    average_embedding = np.mean(np.array(embeddings), axis=0)
    average_embedding = average_embedding / np.linalg.norm(average_embedding)

    save_student(student_id, name, average_embedding)

    print("\n================================")
    print("     ✅ STUDENT REGISTERED!")
    print("================================")
    print("Student ID:", student_id)
    print("Name:", name)
    print("Samples:", total_samples)
    print("Embedding size:", len(average_embedding))

    return True


def register_student():
    print("\n================================")
    print("      STUDENT REGISTRATION")
    print("================================")
    student_id = input("Enter Student ID: ").strip()
    name = input("Enter Student Name: ").strip()

    return register_student_with_data(student_id, name)


if __name__ == "__main__":
    register_student()