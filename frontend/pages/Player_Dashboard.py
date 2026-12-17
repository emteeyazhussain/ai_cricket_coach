import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Player Dashboard",
    layout="wide"
)

st.title("🏏 Player Performance Dashboard")

# Check file exists
if not os.path.exists("data/sessions.csv"):
    st.warning("No session data found yet.")
    st.stop()

# Load data
df = pd.read_csv("data/sessions.csv")

if len(df) == 0:
    st.warning("No sessions recorded.")
    st.stop()

# Safe column checks
batting_avg = (
    round(df["batting_score"].mean(), 1)
    if "batting_score" in df.columns
    else 0
)

bat_speed_avg = (
    round(df["bat_speed"].mean(), 1)
    if "bat_speed" in df.columns
    else 0
)

best_shot = (
    df["shot"].mode()[0]
    if "shot" in df.columns
    else "N/A"
)

total_sessions = len(df)

# Metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Sessions",
    total_sessions
)

col2.metric(
    "Avg Batting Score",
    batting_avg
)

col3.metric(
    "Avg Bat Speed",
    bat_speed_avg
)

col4.metric(
    "Best Shot",
    best_shot
)

st.divider()

# Batting Score Trend
if "batting_score" in df.columns:

    st.subheader("📈 Batting Score Trend")

    st.line_chart(
        df["batting_score"]
    )

# Bat Speed Trend
if "bat_speed" in df.columns:

    st.subheader("⚡ Bat Speed Trend")

    st.line_chart(
        df["bat_speed"]
    )

# Shot Distribution
if "shot" in df.columns:

    st.subheader("🎯 Shot Distribution")

    shot_counts = (
        df["shot"]
        .value_counts()
    )

    st.bar_chart(
        shot_counts
    )

# Session Table
st.subheader("📋 Session History")

st.dataframe(
    df,
    use_container_width=True
)