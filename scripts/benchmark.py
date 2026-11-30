import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
from src.database import get_all_students
from src.vision import AntiProxyEngine


def run_benchmark():
    students = get_all_students()
    if not students:
        print("Enroll at least one student first: python scripts/enroll.py")
        return

    engine = AntiProxyEngine(ear_thresh=0.21, sim_thresh=0.50)
    cap = cv2.VideoCapture(0)
    latencies = []
    genuine_trials = 0
    genuine_matches = 0

    try:
        print("\n[Phase 1] Real User & CPU Latency Test (60 frames) - Blink naturally...")
        for _ in range(60):
            ret, frame = cap.read()
            if not ret:
                break
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            blink_ok, _ = engine.check_blink(rgb)
            if blink_ok:
                genuine_trials += 1
                emb = engine.get_embedding(frame)
                if emb is not None:
                    roll_no, _, _ = engine.identify(emb, students)
                    if roll_no is not None:
                        genuine_matches += 1
                engine.reset_blink()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            cv2.imshow("Benchmark Phase 1: Real User", frame)
            cv2.waitKey(1)

        print("\n[Phase 2] Spoof Attack Test (60 frames) - Hold a phone photo up to the camera...")
        time.sleep(2)
        engine.reset_blink()
        spoof_accepted = 0
        spoof_frames = 60

        for _ in range(spoof_frames):
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            blink_ok, _ = engine.check_blink(rgb)
            if blink_ok:
                emb = engine.get_embedding(frame)
                if emb is not None:
                    roll_no, _, _ = engine.identify(emb, students)
                    if roll_no is not None:
                        spoof_accepted += 1
                engine.reset_blink()
            cv2.imshow("Benchmark Phase 2: Phone Spoof", frame)
            cv2.waitKey(1)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    avg_ms = float(np.mean(latencies))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    apcer = (spoof_accepted / spoof_frames) * 100.0
    bpcer = (
        ((genuine_trials - genuine_matches) / genuine_trials) * 100.0
        if genuine_trials > 0
        else 0.0
    )
    acer = (apcer + bpcer) / 2.0

    print("\n================ BENCHMARK RESULTS ================")
    print(f"CPU Throughput           : {fps:.1f} FPS ({avg_ms:.1f} ms/frame)")
    print(f"APCER (Spoof Bypass Rate): {apcer:.2f}% ({spoof_accepted}/{spoof_frames} frames)")
    print(f"BPCER (False Reject Rate): {bpcer:.2f}%")
    print(f"ACER  (Avg Error Rate)   : {acer:.2f}%")
    print("===================================================")


if __name__ == "__main__":
    run_benchmark()