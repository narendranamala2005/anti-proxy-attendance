import cv2
import streamlit as st
from src.database import (
    init_db,
    get_all_students,
    mark_attendance,
    get_attendance_report,
    get_attendance_summary,
)
from src.vision import AntiProxyEngine

st.set_page_config(page_title="Anti-Proxy Attendance System", layout="wide")
init_db()


@st.cache_resource
def load_engine():
    return AntiProxyEngine(ear_thresh=0.21, sim_thresh=0.50)


engine = load_engine()
students = get_all_students()

st.title("Anti-Proxy Biometric Attendance System")
subject = st.sidebar.selectbox(
    "Select Lecture Subject",
    ["Digital Signal Processing", "Embedded Systems", "Machine Learning", "Computer Networks"],
)
run_camera = st.sidebar.toggle("Start Live Attendance Scanner")
st.sidebar.metric("Enrolled Students", len(students))

if len(students) == 0:
    st.warning("No students enrolled yet. Run `python scripts/enroll.py` in your terminal first.")

col1, col2 = st.columns([3, 2])
frame_window = col1.empty()
status_box = col1.empty()

with col2:
    tab1, tab2 = st.tabs(["Today's Logs", "75% Shortage Tracker"])
    log_placeholder = tab1.empty()
    summary_placeholder = tab2.empty()

if run_camera:
    cap = cv2.VideoCapture(0)
    while run_camera:
        ret, frame = cap.read()
        if not ret:
            st.error("Unable to access webcam.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        blink_ok, ear = engine.check_blink(rgb)

        if not blink_ok:
            status_box.warning(f"Liveness Gate: Please blink naturally (EAR: {ear:.2f})")
        else:
            emb = engine.get_embedding(frame)
            if emb is not None:
                roll_no, name, score = engine.identify(emb, students)
                if roll_no:
                    newly_marked = mark_attendance(roll_no, subject)
                    if newly_marked:
                        status_box.success(
                            f"Verified & Marked: {name} ({roll_no}) | Similarity: {score:.2f}"
                        )
                    else:
                        status_box.info(f"Already Marked Today: {name} ({roll_no})")
                else:
                    status_box.error(f"Unknown Face Rejected (Max Similarity: {score:.2f})")
            engine.reset_blink()

        frame_window.image(rgb, channels="RGB")
        log_placeholder.dataframe(get_attendance_report(subject))
        summary_placeholder.dataframe(get_attendance_summary(subject))

    cap.release()
else:
    df_logs = get_attendance_report(subject)
    df_summary = get_attendance_summary(subject)
    log_placeholder.dataframe(df_logs)
    summary_placeholder.dataframe(df_summary)

    if not df_logs.empty:
        csv = df_logs.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export Attendance Log (CSV)",
            csv,
            f"{subject.lower().replace(' ', '_')}_attendance.csv",
            "text/csv",
        )
