import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Coach", page_icon="🤖")

st.title("🤖 AI Coach")

csv_path = "data/sessions.csv"

if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
    st.info("No session data available yet. Run a video analysis to see your AI Coach report.")
else:
    df = pd.read_csv(csv_path)

    if df.empty:
        st.info("Session history is empty.")
    else:
        latest = df.iloc[-1]

        # ---------------------------
        # Top Metrics Section
        # ---------------------------
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Batting Score",
                int(latest["batting_score"])
            )

        with col2:
            if len(df) > 1:
                first_score = df.iloc[0]["batting_score"]
                latest_score = latest["batting_score"]

                if first_score > 0:
                    improvement = (
                        (latest_score - first_score) / first_score
                    ) * 100

                    st.metric(
                        "Improvement %",
                        f"{round(float(improvement), 1)}%"
                    )
                else:
                    st.metric("Improvement %", "0.0%")
            else:
                st.metric("Improvement %", "N/A (1 Session)")

        # ---------------------------
        # Session Summary Report
        # ---------------------------
        st.subheader("Session Summary")

        st.success("Good footwork and balance.")
        st.warning("Head movement detected.")
        st.info("Practice shadow batting drills.")