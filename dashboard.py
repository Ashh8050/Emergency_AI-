# -------------------- IMPORTS --------------------
import streamlit as st
import pandas as pd
import folium
from streamlit_folium import folium_static
import pickle
import numpy as np
import random

# -------------------- PAGE SETUP --------------------
st.set_page_config(page_title="AI Emergency Response Predictor", layout="wide")

st.title("🚑 AI Emergency Response Predictor")
st.write("Predicts emergency risk using past data and live inputs")

# -------------------- LOAD MODEL --------------------
model = pickle.load(open("model.pkl", "rb"))

# -------------------- LIVE INPUT SECTION --------------------
st.subheader("🔴 Live Emergency Risk Prediction")

col1, col2 = st.columns(2)

with col1:
    lat = st.number_input("Latitude", value=12.9716, format="%.4f")
    lon = st.number_input("Longitude", value=77.5946, format="%.4f")

with col2:
    hour = st.slider("Hour of the day", 0, 23, 18)
    day = st.selectbox("Day of week (1=Mon, 7=Sun)", [1,2,3,4,5,6,7])

weather = st.selectbox("Weather condition", ["Clear", "Rain", "Fog"])

# -------------------- PREDICTION LOGIC --------------------
if st.button("Predict Risk"):
    sample = np.array([[lat, lon, hour, day]])
    prediction = model.predict(sample)

    # Weather impact
    risk_modifier = 0
    if weather in ["Rain", "Fog"]:
        risk_modifier = 1

    final_risk = min(prediction[0] + risk_modifier, 2)

    levels = ["Low 🟢", "Medium 🟡", "High 🔴"]
    st.success(f"Predicted Emergency Risk: {levels[final_risk]}")

# -------------------- REAL-TIME SIMULATION --------------------
st.subheader("📡 Live Emergency Feed (Simulation)")

sim_event = False
sim_lat, sim_lon = None, None

if st.button("Simulate New Emergency"):
    sim_lat = round(random.uniform(12.90, 13.00), 4)
    sim_lon = round(random.uniform(77.55, 77.70), 4)
    sim_event = True
    st.warning(f"New emergency detected at ({sim_lat}, {sim_lon})")

# -------------------- LOAD DATA --------------------
df = pd.read_csv("data/accidents.csv")

# -------------------- MAP SECTION --------------------
st.subheader("🗺️ Emergency Risk Map")

m = folium.Map(
    location=[df.latitude.mean(), df.longitude.mean()],
    zoom_start=12
)

# Past accident markers
for _, row in df.iterrows():
    color = "green"
    if row.severity == "Medium":
        color = "orange"
    elif row.severity == "High":
        color = "red"

    folium.CircleMarker(
        location=[row.latitude, row.longitude],
        radius=5,
        color=color,
        fill=True,
        fill_opacity=0.6
    ).add_to(m)

# Simulated live emergency marker
if sim_event:
    folium.Marker(
        [sim_lat, sim_lon],
        popup="Live Emergency",
        icon=folium.Icon(color="red", icon="plus")
    ).add_to(m)

folium_static(m)

# -------------------- DATA TABLE --------------------
st.subheader("📊 Historical Emergency Data")
st.dataframe(df)