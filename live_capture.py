import cv2

def capture_face(save_path="live_face.jpg"):
    cap = cv2.VideoCapture(0)
    print("Press SPACE to capture face")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.rectangle(frame, (200, 100), (440, 380), (0, 255, 0), 2)
        cv2.imshow("Live Capture", frame)

        key = cv2.waitKey(1)
        if key == 32:  # SPACE key
            cv2.imwrite(save_path, frame)
            print("✅ Face captured")
            break

        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_face()
