import streamlit as st
import pandas as pd
import os

st.title("🏆 Personal Best")

csv_file = "data/sessions.csv"

if not os.path.exists(csv_file):
    st.warning("No session data found.")
    st.stop()

df = pd.read_csv(csv_file)

best_score = df["batting_score"].max()

best_row = df.loc[
    df["batting_score"].idxmax()
]

st.metric(
    "Highest Batting Score",
    round(best_score, 1)
)

st.write("### Best Session")

st.write(
    "Shot:",
    best_row["shot"]
)

st.write(
    "Confidence:",
    round(best_row["confidence"], 1),
    "%"
)

st.write(
    "Head Stability:",
    round(best_row["head_stability"], 1)
)

st.write(
    "Bat Speed:",
    round(best_row["bat_speed"], 1)
)

st.write(
    "Footwork:",
    round(best_row["footwork_score"], 1)
)