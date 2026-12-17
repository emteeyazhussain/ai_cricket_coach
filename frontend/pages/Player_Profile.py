import streamlit as st
import pandas as pd

st.title("🏏 Player Profile")

df = pd.read_csv("data/players.csv")

player = df.iloc[0]

st.subheader(player["name"])

col1,col2 = st.columns(2)

col1.metric("Age", player["age"])
col2.metric("Role", player["role"])

st.write("Batting Style:", player["batting_style"])
st.write("Academy:", player["academy"])