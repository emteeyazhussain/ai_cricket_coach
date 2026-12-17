import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Player Dashboard",
    layout="wide"
)

st.title("🏏 Player Dashboard")

csv_file = "data/sessions.csv"

if not os.path.exists(csv_file):
    st.warning("No session data available yet.")
    st.stop()

df = pd.read_csv(csv_file)

if len(df) == 0:
    st.warning("No session data available.")
    st.stop()

# =====================
# TOP METRICS
# =====================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Sessions",
        len(df)
    )

with col2:
    st.metric(
        "Average Score",
        round(df["batting_score"].mean(), 1)
    )

with col3:
    st.metric(
        "Best Score",
        round(df["batting_score"].max(), 1)
    )

with col4:
    st.metric(
        "Max Bat Speed",
        round(df["bat_speed"].max(), 1)
    )

# =====================
# SCORE TREND
# =====================

st.subheader("📈 Batting Score Progress")

st.line_chart(
    df["batting_score"]
)

# =====================
# HEAD STABILITY
# =====================

st.subheader("🧠 Head Stability")

st.line_chart(
    df["head_stability"]
)

# =====================
# FOOTWORK
# =====================

st.subheader("🦶 Footwork Score")

st.line_chart(
    df["footwork_score"]
)

# =====================
# BAT SPEED
# =====================

st.subheader("🏏 Bat Speed")

st.line_chart(
    df["bat_speed"]
)

# =====================
# SHOT DISTRIBUTION
# =====================

if "shot" in df.columns:

    st.subheader("🎯 Shot Distribution")

    shot_counts = df["shot"].value_counts()

    st.bar_chart(
        shot_counts
    )

# =====================
# RECENT SESSIONS
# =====================

st.subheader("📋 Recent Sessions")

st.dataframe(
    df.tail(10),
    use_container_width=True
)