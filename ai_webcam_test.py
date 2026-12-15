import cv2
from face_recognition import FaceRecognition

print("Starting AI webcam...")

# Initialize face recognition system
face_system = FaceRecognition()

# Attempt initialization across common Windows backends
camera = None
backends = [
    ("Default Backend", cv2.CAP_ANY),
    ("MSMF (Media Foundation)", cv2.CAP_MSMF),
    ("DirectShow", cv2.CAP_DSHOW)
]

for backend_name, backend_id in backends:
    print(f"Trying camera with {backend_name}...")
    temp_cam = cv2.VideoCapture(0, backend_id)
    
    # Configure format and resolution
    temp_cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    temp_cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    temp_cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if temp_cam.isOpened():
        # Test frame read
        ret, test_frame = temp_cam.read()
        if ret and test_frame is not None:
            camera = temp_cam
            print(f"✅ Camera successfully connected using {backend_name}!")
            break
        else:
            temp_cam.release()

if camera is None or not camera.isOpened():
    print("❌ Could not read webcam frames with any driver. Check camera permissions or close other apps using the webcam.")
    exit()

print("Press Q or close the window to quit.")
window_name = "AI Facial Recognition Test"

while True:
    success, frame = camera.read()

    if not success or frame is None:
        print("❌ Frame lost or failed to read.")
        break

    # Detect faces using InsightFace wrapper
    faces = face_system.get_faces(frame)

    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)

        embedding = getattr(face, "embedding", None)
        if embedding is None:
            embedding = face_system.get_embedding(face)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        text_y = max(y1 - 10, 20)
        text = f"Face | Embedding: {len(embedding)}"

        cv2.putText(
            frame,
            text,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow(window_name, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break

camera.release()
cv2.destroyAllWindows()
print("AI webcam test finished.")