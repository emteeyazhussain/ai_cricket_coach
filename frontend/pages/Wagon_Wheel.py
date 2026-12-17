import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

st.title("🏏 Wagon Wheel")

try:

    df = pd.read_csv(
        "data/sessions.csv"
    )

except:

    st.warning(
        "No session data available."
    )

    st.stop()

ANGLE_MAP = {
    "Cover": 45,
    "Point": 90,
    "Mid Wicket": -45,
    "Fine Leg": -90
}

fig, ax = plt.subplots(
    figsize=(8,8)
)

circle = plt.Circle(
    (0,0),
    80,
    fill=False
)

ax.add_patch(circle)

for name, angle in ANGLE_MAP.items():

    x = 80 * np.cos(
        np.radians(angle)
    )

    y = 80 * np.sin(
        np.radians(angle)
    )

    ax.plot(
        [0,x],
        [0,y]
    )

    ax.text(
        x,
        y,
        name
    )

SHOT_MAP = {
    "Flick": "Mid Wicket",
    "Sweep": "Fine Leg",
    "Square Cut": "Point",
    "Lofted Offside": "Cover",
    "Lofted Legside": "Mid Wicket"
}

for _, row in df.iterrows():

    direction = SHOT_MAP.get(
        row["shot"],
        "Unknown"
    )

    if direction not in ANGLE_MAP:
        continue

    angle = ANGLE_MAP[direction]

    r = np.random.randint(
        20,
        80
    )

    x = r * np.cos(
        np.radians(angle)
    )

    y = r * np.sin(
        np.radians(angle)
    )

    ax.scatter(
        x,
        y,
        s=100
    )

ax.set_xlim(-100,100)
ax.set_ylim(-100,100)
ax.set_aspect("equal")

st.pyplot(fig)