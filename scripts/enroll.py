import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
from src.database import init_db, add_student
from src.vision import AntiProxyEngine


def enroll():
    init_db()
    print("Initializing face recognition engine (first run downloads ArcFace weights)...")
    engine = AntiProxyEngine()

    roll_no = input("Enter Student Roll Number: ").strip()
    name = input("Enter Student Full Name: ").strip()

    if not roll_no or not name:
        print("Roll number and name are required.")
        return

    cap = cv2.VideoCapture(0)
    embeddings = []
    prompts = ["Front", "Slight Left", "Slight Right", "Slight Up", "Slight Down"]

    print("Press SPACE to capture 5 angles. Press Q to quit.")

    while len(embeddings) < 5:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        angle_hint = prompts[len(embeddings)]
        cv2.putText(
            display,
            f"Sample {len(embeddings) + 1}/5 ({angle_hint}) - Press SPACE",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Student Enrollment", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            emb = engine.get_embedding(frame)
            if emb is not None:
                embeddings.append(emb)
                print(f"Captured {len(embeddings)}/5 ({angle_hint})")
            else:
                print("No face detected. Ensure good lighting and try again.")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(embeddings) == 5:
        mean_emb = np.mean(embeddings, axis=0)
        mean_emb /= np.linalg.norm(mean_emb)
        add_student(roll_no, name, mean_emb)
        print(f"Successfully enrolled {name} ({roll_no})!")
    else:
        print("Enrollment cancelled before capturing 5 samples.")


if __name__ == "__main__":
    enroll()
