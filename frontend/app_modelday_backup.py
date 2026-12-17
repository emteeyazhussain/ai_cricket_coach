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
# MAIN CONTENT
# =====================
video = st.file_uploader(
    "Upload Batting Video",
    type=["mp4", "mov", "avi"]
)

if video:
    st.video(video)

    if st.button("Analyze"):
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

            print("STATUS:", response.status_code)
            print("TEXT:", response.text)

            if response.status_code != 200:

                st.error(
                    f"Backend Error: {response.status_code}"
                )

                st.text(response.text)

                st.stop()

            result = response.json()

            # Generate PDF Report
            pdf_file = create_report(
                name,
                result
            )

            # Map shots to field directions
            SHOT_MAP = {
                "Flick": "Mid Wicket",
                "Sweep": "Fine Leg",
                "Square Cut": "Point",
                "Lofted Offside": "Cover",
                "Lofted Legside": "Mid Wicket"
            }
            direction = SHOT_MAP.get(
                result.get("shot", ""),
                "Unknown"
            )

            # Format current date and time
            now = datetime.now()
            date = now.strftime("%Y-%m-%d")
            time = now.strftime("%I:%M %p")

            # Extract clip name/path from response
            clip_name = result.get("clip_path", "")

            # Fix 3: Updated session_data column layout
            session_data = pd.DataFrame([
                {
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
            ])

            # Ensure 'data' directory exists before writing
            os.makedirs("data", exist_ok=True)
            csv_file = "data/sessions.csv"

            if os.path.exists(csv_file):
                session_data.to_csv(
                    csv_file,
                    mode="a",
                    header=False,
                    index=False
                )
            else:
                session_data.to_csv(
                    csv_file,
                    index=False
                )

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
        if result.get("best_frame"):
            st.image(
                result["best_frame"],
                use_container_width=True
            )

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