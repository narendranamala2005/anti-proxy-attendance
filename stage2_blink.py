import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Stage 2: Standalone Eye Aspect Ratio (EAR) Blink Liveness Detector
MODEL_DIR = "data"
MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
EAR_THRESHOLD = 0.21


def ensure_model():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe FaceLandmarker model (3.6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


def eye_aspect_ratio(landmarks, indices, w: int, h: int) -> float:
    pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in indices])
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = np.linalg.norm(pts[0] - pts[3])
    return float((v1 + v2) / (2.0 * horiz + 1e-6))


def main():
    ensure_model()
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    eye_closed = False
    blink_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)

        ear = 0.0
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            ear = (
                eye_aspect_ratio(lm, LEFT_EYE, w, h)
                + eye_aspect_ratio(lm, RIGHT_EYE, w, h)
            ) / 2.0

            # Draw eye landmark dots
            for idx in LEFT_EYE + RIGHT_EYE:
                cx, cy = int(lm[idx].x * w), int(lm[idx].y * h)
                cv2.circle(frame, (cx, cy), 2, (0, 255, 255), -1)

            # State machine: Open -> Closed -> Open = 1 Verified Blink
            if ear < EAR_THRESHOLD:
                eye_closed = True
            elif eye_closed and ear >= EAR_THRESHOLD:
                eye_closed = False
                blink_count += 1

        cv2.putText(
            frame,
            f"EAR: {ear:.2f} | Verified Blinks: {blink_count}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Stage 2: Blink Liveness Test (Press Q to Quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
