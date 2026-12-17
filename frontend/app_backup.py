import os
import sys

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from datetime import datetime
import pandas as pd
import requests
import streamlit as st
from backend.report_generator import create_report

# Create output folders
os.makedirs("best_shots", exist_ok=True)
os.makedirs("clips", exist_ok=True)
os.makedirs("data", exist_ok=True)

# --------------------------------------------------
# SESSION CONTROL STATE
# --------------------------------------------------
if "session_status" not in st.session_state:
    st.session_state.session_status = "idle"
if "analysis_paused" not in st.session_state:
    st.session_state.analysis_paused = False
if "session_started_at" not in st.session_state:
    st.session_state.session_started_at = None
if "session_saved" not in st.session_state:
    st.session_state.session_saved = False

# Session data storage across reruns
if "session_data" not in st.session_state:
    st.session_state.session_data = []
if "score_history" not in st.session_state:
    st.session_state.score_history = []
if "shot_history" not in st.session_state:
    st.session_state.shot_history = []
if "best_score" not in st.session_state:
    st.session_state.best_score = 0.0
if "best_frame" not in st.session_state:
    st.session_state.best_frame = None

# Page Configuration
st.set_page_config(
    page_title="AI Cricket Coach",
    layout="wide"
)

st.title("🏏 AI Cricket Coach")

# =====================
# SIDEBAR: Registration
# =====================
st.sidebar.header("Player Registration")
name = st.sidebar.text_input("Name")
age = st.sidebar.number_input("Age", min_value=10, max_value=60)
role = st.sidebar.selectbox(
    "Role",
    ["Batsman", "Bowler", "All Rounder", "Wicket Keeper"]
)
batting_style = st.sidebar.selectbox(
    "Batting Style",
    ["Right Hand", "Left Hand"]
)
academy = st.sidebar.text_input("Academy")

# =====================
# SESSION CONTROL BUTTONS
# =====================
st.subheader("🎛️ Session Controls")
btn_col1, btn_col2, btn_col3, btn_col4, btn_col5 = st.columns(5)

with btn_col1:
    if st.button("▶️ Start Session"):
        st.session_state.session_status = "running"
        st.session_state.analysis_paused = False
        st.session_state.session_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.session_saved = False
        st.session_state.session_data = []
        st.session_state.score_history = []
        st.session_state.shot_history = []
        st.session_state.best_score = 0.0
        st.session_state.best_frame = None
        st.success("Session started.")

with btn_col2:
    if st.button("⏸️ Pause Analysis"):
        if st.session_state.session_status == "running":
            st.session_state.analysis_paused = True
            st.session_state.session_status = "paused"
            st.info("Analysis paused.")

with btn_col3:
    if st.button("▶️ Resume Analysis"):
        if st.session_state.session_status == "paused":
            st.session_state.analysis_paused = False
            st.session_state.session_status = "running"
            st.success("Analysis resumed.")

with btn_col4:
    if st.button("⏹️ End Session"):
        st.session_state.session_status = "ended"
        st.session_state.analysis_paused = False
        st.warning("Session ended.")

with btn_col5:
    if st.button("📄 Save Report"):
        if st.session_state.session_data:
            PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            DATA_DIR = os.path.join(PROJECT_DIR, "data")
            os.makedirs(DATA_DIR, exist_ok=True)
            csv_file = os.path.join(DATA_DIR, "sessions.csv")

            df_session = pd.DataFrame(st.session_state.session_data)
            if os.path.exists(csv_file):
                df_session.to_csv(csv_file, mode="a", header=False, index=False)
            else:
                df_session.to_csv(csv_file, index=False)
            
            st.session_state.session_saved = True
            st.success("Session data saved to CSV!")
        else:
            st.warning("No session data available to save.")

st.write(f"**Session Status:** `{st.session_state.session_status.upper()}`")

# =====================
# MAIN CONTENT
# =====================
video = st.file_uploader(
    "Upload Batting Video",
    type=["mp4", "mov", "avi"]
)

if video:
    st.video(video)

    if st.button("Analyze"):
        if st.session_state.session_status == "ended":
            st.error("Session has ended. Please start a new session.")
        elif st.session_state.analysis_paused:
            st.warning("Analysis is currently paused. Please resume the session first.")
        else:
            with st.spinner("Analyzing..."):
                files = {
                    "file": (
                        video.name,
                        video.getvalue()
                    )
                }

                response = requests.post(
                    "http://127.0.0.1:8000/analyze-video",
                    files=files
                )

                if response.status_code != 200:
                    st.error(f"Backend Error: {response.status_code}")
                    st.text(response.text)
                    st.stop()

                result = response.json()

                # Generate PDF Report
                pdf_file = create_report(name, result)

                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%I:%M %p")
                clip_name = result.get("clip_path", "")

                # Record session item
                shot_info = {
                    "date": date,
                    "time": time,
                    "video": video.name,
                    "shot": result.get("shot", ""),
                    "confidence": result.get("confidence", 0),
                    "batting_score": result.get("batting_score", 0),
                    "head_stability": result.get("head_stability", 0),
                    "bat_speed": result.get("bat_speed", 0),
                    "footwork_score": result.get("footwork_score", 0),
                    "clip_path": clip_name
                }
                
                # Persist data across Streamlit reruns
                st.session_state.session_data.append(shot_info)
                st.session_state.score_history.append(result.get("batting_score", 0))
                st.session_state.shot_history.append(result.get("shot", "Unknown"))
                
                curr_score = result.get("batting_score", 0.0)
                if curr_score > st.session_state.best_score:
                    st.session_state.best_score = curr_score
                    st.session_state.best_frame = result.get("best_frame")

            st.success("Analysis Complete")

            # ---------------------------
            # Strengths & Weaknesses
            # ---------------------------
            st.subheader("Strengths")
            for s in result.get("strengths", []):
                st.success(s)

            st.subheader("Weaknesses")
            for w in result.get("weaknesses", []):
                st.warning(w)

            # ---------------------------
            # Recommended Drills
            # ---------------------------
            st.subheader("Recommended Drills")
            for d in result.get("drills", []):
                st.info(d)

            # ---------------------------
            # Performance Summary
            # ---------------------------
            st.subheader("Performance Summary")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Batting Score", result.get("batting_score", "N/A"))
            with col2:
                st.metric("Shot Detected", result.get("shot", "Unknown"))
            with col3:
                st.metric("Confidence", f"{result.get('confidence', 0.0)}%")

            # ---------------------------
            # Technique Metrics Breakdown
            # ---------------------------
            col4, col5, col6 = st.columns(3)
            with col4:
                st.metric("Head Stability", result.get("head_stability", "N/A"))
            with col5:
                st.metric("Bat Speed", result.get("bat_speed", "N/A"))
            with col6:
                st.metric("Footwork Score", result.get("footwork_score", "N/A"))

            # ---------------------------
            # Player Information
            # ---------------------------
            st.subheader("Player Information")
            st.write("Name:", name)
            st.write("Age:", age)
            st.write("Role:", role)
            st.write("Batting Style:", batting_style)
            st.write("Academy:", academy)

            # ---------------------------
            # Best Shot Frame
            # ---------------------------
            st.subheader("📸 Best Shot Frame")

            best_frame = result.get("best_frame")

            if best_frame:
                project_dir = os.path.dirname(
                    os.path.dirname(os.path.abspath(__file__))
                )

                if not os.path.isabs(best_frame):
                    best_frame = os.path.join(project_dir, best_frame)

                if os.path.isfile(best_frame):
                    st.image(
                        best_frame,
                        caption="Best Shot Frame",
                        use_container_width=True
                    )
                else:
                    st.warning(f"Best shot image was not found: {best_frame}")
            else:
                st.info("The backend did not return a best shot frame.")

            # ---------------------------
            # Shot Replay
            # ---------------------------
            st.subheader("🎥 Shot Replay")
            if result.get("clip_path") and os.path.exists(result["clip_path"]):
                st.video(result["clip_path"])

            # ---------------------------
            # AI Coach Feedback
            # ---------------------------
            st.subheader("🤖 AI Coach Feedback")
            feedback = []
            if result.get("head_stability", 100) < 70:
                feedback.append("Keep your head more stable during the shot.")
            if result.get("footwork_score", 100) < 80:
                feedback.append("Improve front foot movement.")
            if result.get("bat_speed", 100) < 50:
                feedback.append("Increase bat swing speed.")

            if len(feedback) == 0:
                st.success("Excellent batting technique detected.")
            else:
                for item in feedback:
                    st.warning(item)

            # ---------------------------
            # Download Report
            # ---------------------------
            if pdf_file and os.path.exists(pdf_file):
                with open(pdf_file, "rb") as pdf:
                    st.download_button(
                        label="📄 Download Report",
                        data=pdf,
                        file_name="cricket_report.pdf",
                        mime="application/pdf"
                    )