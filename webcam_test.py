import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("❌ Could not open the webcam.")
    exit()

print("✅ Webcam opened successfully!")
print("Press Q to close the webcam.")

while True:

    success, frame = camera.read()

    if not success:
        print("❌ Could not read frame.")
        break

    cv2.imshow("Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Webcam test finished.")