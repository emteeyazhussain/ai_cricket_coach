import streamlit as st
import pandas as pd
import os

st.title("📊 Advanced Analytics")

if not os.path.exists("data/sessions.csv"):
    st.warning("No session data found")
    st.stop()

df = pd.read_csv("data/sessions.csv")

st.subheader("Performance Metrics")

if "bat_speed" in df.columns:
    st.metric(
        "Average Bat Speed",
        round(df["bat_speed"].mean(),1)
    )

if "sweet_spot" in df.columns:
    st.metric(
        "Average Sweet Spot",
        round(df["sweet_spot"].mean(),1)
    )

if "overall_score" in df.columns:
    st.metric(
        "Average Shot Quality",
        round(df["overall_score"].mean(),1)
    )

if "shot" in df.columns:
    st.metric(
        "Most Played Shot",
        df["shot"].mode()[0]
    )
if "bat_speed" in df.columns:

    st.subheader("Bat Speed Trend")

    st.line_chart(
        df["bat_speed"]
    )
if "sweet_spot" in df.columns:

    st.subheader("Sweet Spot Trend")

    st.line_chart(
        df["sweet_spot"]
    )
if "shot" in df.columns:

    st.subheader("Shot Distribution")

    st.bar_chart(
        df["shot"].value_counts()
    )