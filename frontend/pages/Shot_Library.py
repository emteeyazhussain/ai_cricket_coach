import streamlit as st
import pandas as pd
import os

st.title("🎥 Shot Library")

csv_file = "data/sessions.csv"

if not os.path.exists(csv_file):
    st.warning("No sessions available yet.")
    st.stop()

df = pd.read_csv(csv_file)

if len(df) == 0:
    st.warning("No shots recorded yet.")
    st.stop()

for index, row in df.iterrows():

    st.markdown("---")

    st.subheader(
        f"🏏 {row.get('shot', 'Unknown Shot')}"
    )

    if "date" in df.columns:
        st.write(
            f"📅 {row['date']}"
        )

    if "time" in df.columns:
        st.write(
            f"⏰ {row['time']}"
        )

    st.write(
        f"🎯 Score: {row.get('batting_score', 0)}"
    )

    clip_path = row.get("clip_path", "")

    if (
        isinstance(clip_path, str)
        and os.path.exists(clip_path)
    ):
        st.video(clip_path)

    else:
        st.warning(
            "Clip not found."
        )