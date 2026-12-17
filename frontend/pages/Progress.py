

import streamlit as st
import pandas as pd
import os

st.title("📈 Progress Analytics")

csv_file = "data/sessions.csv"

if not os.path.exists(csv_file):
    st.warning("No session data available yet.")
    st.info("Analyze at least one batting video first.")
    st.stop()

df = pd.read_csv(csv_file)

st.dataframe(df, use_container_width=True)

st.subheader("Batting Score Trend")
st.line_chart(df["batting_score"])

st.subheader("Head Stability Trend")
st.line_chart(df["head_stability"])

st.subheader("Bat Speed Trend")
st.line_chart(df["bat_speed"])

st.subheader("Footwork Trend")
st.line_chart(df["footwork_score"])