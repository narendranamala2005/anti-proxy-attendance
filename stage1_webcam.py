import time
import cv2

# Stage 1: OpenCV Webcam Pipeline & Frame Matrix Basics
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # 3D NumPy array dimensions: (Height, Width, Channels)
    height, width, channels = frame.shape

    # Calculate live Frames Per Second (FPS)
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    # Convert BGR (OpenCV default) to RGB (MediaPipe / Streamlit format)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    info_text = f"Resolution: {width}x{height} | Channels: {channels} | FPS: {int(fps)}"
    cv2.putText(
        frame,
        info_text,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Stage 1: OpenCV Webcam Feed (Press Q to Quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
