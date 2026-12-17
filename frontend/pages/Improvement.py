import streamlit as st
import pandas as pd
import os

st.title("📈 Improvement Tracker")

csv_file = "data/sessions.csv"

if not os.path.exists(csv_file):
    st.warning("No session data found.")
    st.stop()

df = pd.read_csv(csv_file)

if len(df) < 2:
    st.info("Need at least 2 sessions.")
    st.stop()

last_score = df.iloc[-2]["batting_score"]
current_score = df.iloc[-1]["batting_score"]

improvement = (
    (current_score - last_score)
    / last_score
) * 100

st.metric(
    "Improvement %",
    f"{improvement:.1f}%"
)

st.metric(
    "Previous Score",
    round(last_score, 1)
)

st.metric(
    "Current Score",
    round(current_score, 1)
)