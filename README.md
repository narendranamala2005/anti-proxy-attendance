# Anti-Proxy Biometric College Attendance System

A real-time computer vision attendance system built in Python that prevents proxy attendance using **Eye Aspect Ratio (EAR) blink liveness detection** and **512-D ArcFace facial embeddings**.

## System Pipeline

```text
Webcam (BGR Frame)
   │
   ├──► MediaPipe FaceLandmarker (468 landmarks) ──► EAR Blink Gate (< 0.21 → ≥ 0.21)
   │                                                       │
   │                                                Blink Verified? ──(No)──► Block / Wait
   │                                                       │ (Yes)
   └──► InsightFace (RetinaFace + ArcFace) ◄───────────────┘
               │
        512-D Unit Vector (float32)
               │
        Cosine Similarity (np.dot) vs. SQLite BLOBs
               │
        Score ≥ 0.50? ──(Yes)──► SQLite INSERT (UNIQUE roll_no, subject, date)