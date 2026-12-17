import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

st.title("🔥 Shot Heatmap")

try:
    df = pd.read_csv("data/sessions.csv")

except:
    st.warning("No session data found.")
    st.stop()

# Generate field coordinates from shot direction

SHOT_COORDS = {
    "Cover": (70, 70),
    "Point": (0, 80),
    "Mid Wicket": (-70, -40),
    "Fine Leg": (0, -80)
}

x = []
y = []

for _, row in df.iterrows():

    shot = row["shot"]

    if shot == "Flick":
        direction = "Mid Wicket"

    elif shot == "Sweep":
        direction = "Fine Leg"

    elif shot == "Square Cut":
        direction = "Point"

    elif shot == "Lofted Offside":
        direction = "Cover"

    elif shot == "Lofted Legside":
        direction = "Mid Wicket"

    else:
        continue

    px, py = SHOT_COORDS[direction]

    x.append(px + np.random.randint(-15, 15))
    y.append(py + np.random.randint(-15, 15))

fig, ax = plt.subplots(figsize=(8, 8))

sns.kdeplot(
    x=x,
    y=y,
    fill=True,
    cmap="Reds",
    levels=20,
    ax=ax
)

ax.set_title("Shot Density Heatmap")

ax.set_xlim(-100, 100)
ax.set_ylim(-100, 100)

st.pyplot(fig)