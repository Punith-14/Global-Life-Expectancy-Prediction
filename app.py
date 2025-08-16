import streamlit as st
import numpy as np
import pandas as pd
import pickle

# --- Page Configuration ---
st.set_page_config(
    page_title="Global Life Expectancy Predictor",
    page_icon="🌍",
    layout="wide"
)

# --- Load Model, Scaler, Features, and Means ---


@st.cache_resource
def load_artifacts():
    with open('life_expectancy_model.pkl', 'rb') as f_model:
        model = pickle.load(f_model)
    with open('scaler.pkl', 'rb') as f_scaler:
        scaler = pickle.load(f_scaler)
    with open('features.pkl', 'rb') as f_features:
        features = pickle.load(f_features)
    # --- NEW: Load the training means ---
    with open('training_means.pkl', 'rb') as f_means:
        training_means = pickle.load(f_means)
    return model, scaler, features, training_means


model, scaler, features, training_means = load_artifacts()

# --- App Title and Description ---
st.title("🌍 Global Life Expectancy Predictor")
st.markdown("Enter the socio-economic and health indicators for a country in a given year to predict its life expectancy.")
st.markdown("---")

# --- User Input ---
st.header("Enter Country Indicators")
col1, col2, col3 = st.columns(3)

input_data = {}
with col1:
    st.subheader("Demographics & Economy")
    input_data['Year'] = st.slider("Year", 1973, 2026, 2015)
    input_data['GDP per capita (current US$)'] = st.number_input(
        "GDP per Capita (USD)", value=15000.0, format="%.2f")
    input_data['GNI per capita (current US$)'] = st.number_input(
        "GNI per Capita (USD)", value=16000.0, format="%.2f")
    input_data['Unemployment rate (%)'] = st.slider(
        "Unemployment Rate (%)", 0.0, 50.0, 5.0, 0.1)
    input_data['Urban population (% of total population)'] = st.slider(
        "Urban Population (%)", 0.0, 100.0, 55.0, 0.5)

with col2:
    st.subheader("Health & Mortality")
    input_data['Mortality rate, under-5 (per 1,000 live births)'] = st.slider(
        "Under-5 Mortality Rate (per 1k)", 0.0, 200.0, 15.0, 0.5)
    input_data['Current health expenditure per capita (US$)'] = st.number_input(
        "Health Expenditure per Capita (USD)", value=1000.0, format="%.2f")
    input_data['Hospital beds (per 1,000 people)'] = st.slider(
        "Hospital Beds (per 1k)", 0.0, 20.0, 2.5, 0.1)
    input_data['Incidence of HIV (% of population)'] = st.slider(
        "HIV Incidence (%)", 0.0, 5.0, 0.1, 0.01)
    input_data['Alcohol consumption per capita (liters of pure alcohol)'] = st.slider(
        "Alcohol Consumption per Capita (Liters)", 0.0, 20.0, 8.0, 0.1)

with col3:
    st.subheader("Education & Environment")
    input_data['School enrollment, secondary (%)'] = st.slider(
        "Secondary School Enrollment (%)", 0.0, 150.0, 90.0, 1.0)
    input_data['Literacy rate, adult total (% of people ages 15+)'] = st.slider(
        "Adult Literacy Rate (%)", 0.0, 100.0, 85.0, 0.5)
    input_data['PM2.5 air pollution, mean annual exposure'] = st.slider(
        "PM2.5 Air Pollution Exposure", 0.0, 100.0, 20.0, 0.5)

    # --- THE FIX: Fill missing features with the training data mean ---
    for feature in features:
        if feature not in input_data:
            input_data[feature] = training_means[feature]

# --- Prediction Logic ---
if st.button("Predict Life Expectancy", type="primary"):

    input_df = pd.DataFrame([input_data])
    input_df = input_df[features]

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    st.markdown("---")
    st.subheader("Prediction Result")
    st.metric(label="Predicted Life Expectancy",
              value=f"{prediction:.2f} years")

st.markdown("---")
st.info("This model is trained on global life expectancy data and may not be accurate for specific countries or regions. Use with caution.")
