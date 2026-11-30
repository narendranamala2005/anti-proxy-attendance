# Anti-Proxy Biometric College Attendance System

A real-time computer vision attendance system built in Python that prevents proxy attendance using **Eye Aspect Ratio (EAR) blink liveness detection** and **512-D ArcFace facial embeddings**.

## Architecture

- **`stage1_webcam.py`**: OpenCV webcam capture, BGR-to-RGB color space conversion, and live FPS telemetry.
- **`stage2_blink.py`**: Standalone MediaPipe `FaceLandmarker` blink detector for learning EAR geometry.
- **`src/vision.py`**: Two-stage verification pipeline (MediaPipe liveness gate + InsightFace `buffalo_l` cosine similarity matching).
- **`src/database.py`**: Privacy-first SQLite backend storing serialized 2 KB `float32` embedding vectors, composite `UNIQUE` session locks, and `<75%` attendance shortage tracking.
- **`scripts/enroll.py`**: Multi-angle (5-pose) student registration CLI.
- **`app.py`**: Streamlit faculty dashboard with live camera feed, shortage tracker, and CSV export.

## Quickstart

```powershell
# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 2. Test webcam & blink liveness
python stage1_webcam.py
python stage2_blink.py

# 3. Enroll students (5 angles each)
python scripts/enroll.py

# 4. Launch faculty dashboard
streamlit run app.py
```
