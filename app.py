import streamlit as st
import joblib
from pathlib import Path
import json
import pandas as pd
import math

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="centered",
)

st.title("Used Car Price Predictor")

st.write("Estimate the price of a used car in Poland")

@st.cache_resource
def load_model():
    model_path = Path("models/car_price_model.joblib")
    return joblib.load(model_path)

model = load_model()

@st.cache_data
def load_car_options():
    with open("models/car_options.json", "r",
              encoding="utf-8") as file:
        return json.load(file)

car_options = load_car_options()

if "step" not in st.session_state:
    st.session_state.step = 1

if st.session_state.step == 1:

    st.subheader("Choose your car")

    brands = sorted(car_options.keys())

    previous_make = st.session_state.get("car_make")

    selected_make = st.selectbox(
        "Brand",
        brands,
        index=brands.index(previous_make)
        if previous_make in brands else None,
        placeholder="Select a brand",
        filter_mode="prefix"
    )

    available_models = car_options.get(selected_make, [])

    previous_model = st.session_state.get("car_model")

    selected_model = st.selectbox(
        "Model",
        available_models,
        index=available_models.index(previous_model)
        if previous_model in available_models else None,
        placeholder="Select a model",
        filter_mode="prefix",
        disabled=selected_make is None
    )

    if st.button(
        "Continue",
        type="primary",
        disabled=selected_make is None or selected_model is None
    ):
        st.session_state.car_make = selected_make
        st.session_state.car_model = selected_model

        st.session_state.step = 2
        st.rerun()

else:

    selected_make = st.session_state.car_make
    selected_model = st.session_state.car_model

    st.subheader("Vehicle Details")
    st.write(f"{selected_make} {selected_model}")

    encoder = model.named_steps["preprocessor"].named_transformers_["cat"]

    category_options = dict(zip(
        encoder.feature_names_in_,
        encoder.categories_
    ))

    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input(
            "Production Year",
            min_value=1950,
            max_value=2026,
            value=2018
        )

        power_hp = st.number_input(
            "Power (HP)",
            min_value=30,
            max_value=1000,
            value=150
        )

        fuel_type = st.selectbox(
            "Fuel Type",
            category_options["fuel_type"]
        )

    with col2:
        mileage_km = st.number_input(
            "Mileage (km)",
            min_value=0,
            max_value=1000000,
            value=125000,
            step=1000
        )

        if fuel_type == "Electric":
            engine_capacity = st.number_input(
                "Engine Capacity (cc)",
                value=0,
                disabled=True
            )
        else:
            engine_capacity = st.number_input(
                "Engine Capacity (cc)",
                min_value=0 if fuel_type == "Hydrogen" else 1,
                max_value=8382,
                value=1968,
                step=100
            )

        transmission = st.selectbox(
            "Transmission",
            category_options["transmission"]
        )

    body_type = st.selectbox(
        "Body Type",
        category_options["body_type"]
    )

    if st.button("Predict Price", type="primary"):

        vehicle_age = 2026 - year
        annual_mileage = mileage_km / max(vehicle_age, 1)

        car = pd.DataFrame([{
            "make": selected_make,
            "model": selected_model,
            "mileage_km": mileage_km,
            "power_hp": power_hp,
            "engine_capacity": engine_capacity,
            "fuel_type": fuel_type,
            "transmission": transmission,
            "body_type": body_type,
            "vehicle_age": vehicle_age,
            "annual_mileage": annual_mileage
        }])

        predicted_price = model.predict(car)[0]

        if math.isfinite(predicted_price) and predicted_price > 0:
            st.metric(
                "Estimated Car Price",
                f"{predicted_price:,.2f} PLN"
            )

            st.caption(
                "Estimated listing price based on historical market data."
            )
        else:
            st.error("Unable to generate a valid price estimate.")

    if st.button("Back"):
        st.session_state.step = 1
        st.rerun()