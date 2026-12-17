import streamlit as st
import pandas as pd

st.title("📊 Session History")

try:

    df = pd.read_csv(
        "data/sessions.csv"
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    st.subheader("Batting Score Trend")

    st.line_chart(
        df["batting_score"]
    )

    st.subheader("Head Stability Trend")

    st.line_chart(
        df["head_stability"]
    )

    st.subheader("Bat Speed Trend")

    st.line_chart(
        df["bat_speed"]
    )

except Exception:

    st.warning(
        "No session data available."
    )