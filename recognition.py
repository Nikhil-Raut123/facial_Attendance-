
import cv2
import sqlite3
import numpy as np

from face_recognition import FaceRecognition
from attendance import mark_attendance


# ==========================================
# DATABASE
# ==========================================

DATABASE_FILE = "database/attendance.db"


# ==========================================
# RECOGNITION THRESHOLD
# ==========================================

# Temporary threshold.
# We will properly test and tune this later.

THRESHOLD = 0.50


# ==========================================
# LOAD REGISTERED STUDENTS
# ==========================================

def load_students():

    connection = sqlite3.connect(
        DATABASE_FILE
    )

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            students.student_id,
            students.name,
            face_embeddings.embedding
        FROM students
        JOIN face_embeddings
        ON students.student_id =
           face_embeddings.student_id
    """)

    records = cursor.fetchall()

    connection.close()

    students = []

    for student_id, name, embedding_data in records:

        embedding = np.frombuffer(
            embedding_data,
            dtype=np.float32
        )

        students.append({
            "student_id": student_id,
            "name": name,
            "embedding": embedding
        })

    return students


# ==========================================
# RECOGNIZE FACE
# ==========================================

def recognize_face(
    face_system,
    face,
    students
):

    # Get embedding from detected face
    current_embedding = getattr(
        face,
        "embedding",
        None
    )

    if current_embedding is None:

        current_embedding = (
            face_system.get_embedding(face)
        )

    # Normalize embedding
    current_embedding = (
        current_embedding /
        np.linalg.norm(current_embedding)
    )

    best_student = None

    best_score = -1.0

    # Compare with every registered student
    for student in students:

        score = face_system.compare_embeddings(
            current_embedding,
            student["embedding"]
        )

        if score > best_score:

            best_score = score

            best_student = student

    # Check threshold
    if (
        best_student is not None
        and best_score >= THRESHOLD
    ):

        return (
            best_student["student_id"],
            best_student["name"],
            best_score
        )

    return (
        None,
        "Unknown",
        best_score
    )


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print(
        "================================"
    )

    print(
        "    FACE RECOGNITION SYSTEM"
    )

    print(
        "================================"
    )

    # Load students
    students = load_students()

    # Check students
    if not students:

        print(
            "❌ No registered students found."
        )

        return

    # Display registered students
    print(
        "\nRegistered students:"
    )

    for student in students:

        print(
            f"{student['student_id']} - "
            f"{student['name']}"
        )

    # ======================================
    # LOAD DEEP LEARNING MODEL
    # ======================================

    print(
        "\nLoading Deep Learning model..."
    )

    face_system = FaceRecognition()

    # ======================================
    # OPEN WEBCAM
    # ======================================

    camera = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():

        print(
            "❌ Could not open webcam."
        )

        return

    print(
        "\n✅ Webcam started."
    )

    print(
        "Look at the camera."
    )

    print(
        "Press Q to quit."
    )

    # ======================================
    # ATTENDANCE SESSION MEMORY
    # ======================================

    marked_students = set()

    # ======================================
    # WINDOW
    # ======================================

    window_name = "Face Recognition"

    # ======================================
    # RECOGNITION LOOP
    # ======================================

    while True:

        success, frame = camera.read()

        if not success or frame is None:

            print(
                "❌ Could not read webcam frame."
            )

            break

        # Detect faces
        faces = face_system.get_faces(
            frame
        )

        # Process every detected face
        for face in faces:

            # Get bounding box
            x1, y1, x2, y2 = (
                face.bbox.astype(int)
            )

            # Recognize face
            student_id, name, score = (
                recognize_face(
                    face_system,
                    face,
                    students
                )
            )

            # ==================================
            # UNKNOWN FACE
            # ==================================

            if name == "Unknown":

                display_text = (
                    f"Unknown | "
                    f"Score: {score:.2f}"
                )

                box_color = (
                    0,
                    0,
                    255
                )

            # ==================================
            # KNOWN FACE
            # ==================================

            else:

                display_text = (
                    f"{name} | "
                    f"ID: {student_id} | "
                    f"Score: {score:.2f}"
                )

                box_color = (
                    0,
                    255,
                    0
                )

                # ==================================
                # MARK ATTENDANCE ONLY ONCE
                # ==================================

                if student_id not in marked_students:

                    result = mark_attendance(
                        student_id,
                        name
                    )

                    print(
                        result.get(
                            "message",
                            f"Attendance processed for {name}"
                        )
                    )

                    # Remember student
                    marked_students.add(
                        student_id
                    )

            # ==================================
            # DRAW FACE BOX
            # ==================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                2
            )

            # ==================================
            # DRAW TEXT
            # ==================================

            cv2.putText(
                frame,
                display_text,
                (
                    x1,
                    max(y1 - 10, 20)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2
            )

        # ======================================
        # SHOW CAMERA
        # ======================================

        cv2.imshow(
            window_name,
            frame
        )

        # ======================================
        # CHECK KEY
        # ======================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

        # ======================================
        # CHECK WINDOW CLOSE BUTTON
        # ======================================

        try:

            if (
                cv2.getWindowProperty(
                    window_name,
                    cv2.WND_PROP_VISIBLE
                ) < 1
            ):

                break

        except:

            pass

    # ==========================================
    # CLEANUP
    # ==========================================

    camera.release()

    cv2.destroyAllWindows()

    print(
        "\nRecognition stopped."
    )


# ==========================================
# PROGRAM START
# ==========================================

if __name__ == "__main__":

    main()

