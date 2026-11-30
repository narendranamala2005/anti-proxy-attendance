import os
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from insightface.app import FaceAnalysis

MODEL_DIR = "data"
MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def _ensure_landmarker_model():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


class AntiProxyEngine:
    def __init__(self, ear_thresh: float = 0.21, sim_thresh: float = 0.50):
        self.ear_thresh = ear_thresh
        self.sim_thresh = sim_thresh
        self.eye_closed = False
        self.blink_verified = False

        _ensure_landmarker_model()
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)

        self.recognizer = FaceAnalysis(
            name="buffalo_l", providers=["CPUExecutionProvider"]
        )
        self.recognizer.prepare(ctx_id=0, det_size=(640, 640))

    @staticmethod
    def _eye_aspect_ratio(landmarks, indices, w: int, h: int) -> float:
        pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in indices])
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        horiz = np.linalg.norm(pts[0] - pts[3])
        return float((v1 + v2) / (2.0 * horiz + 1e-6))

    def check_blink(self, frame_rgb) -> tuple[bool, float]:
        h, w, _ = frame_rgb.shape
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self.face_landmarker.detect(mp_image)

        if not results.face_landmarks:
            self.eye_closed = False
            return False, 0.0

        lm = results.face_landmarks[0]
        ear = (
            self._eye_aspect_ratio(lm, LEFT_EYE, w, h)
            + self._eye_aspect_ratio(lm, RIGHT_EYE, w, h)
        ) / 2.0

        if ear < self.ear_thresh:
            self.eye_closed = True
        elif self.eye_closed and ear >= self.ear_thresh:
            self.eye_closed = False
            self.blink_verified = True

        return self.blink_verified, ear

    def reset_blink(self):
        self.eye_closed = False
        self.blink_verified = False

    def get_embedding(self, frame_bgr) -> np.ndarray | None:
        faces = self.recognizer.get(frame_bgr)
        if not faces:
            return None
        largest = max(
            faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        )
        return largest.normed_embedding

    def identify(self, embedding: np.ndarray, students: list):
        best_roll, best_name, best_score = None, None, -1.0
        for roll_no, name, db_emb in students:
            score = float(np.dot(embedding, db_emb))
            if score > best_score:
                best_roll, best_name, best_score = roll_no, name, score

        if best_score >= self.sim_thresh:
            return best_roll, best_name, best_score
        return None, None, best_score
