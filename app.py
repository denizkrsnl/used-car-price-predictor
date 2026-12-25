import streamlit as st
import joblib
from pathlib import Path
import json
import pandas as pd
import math
import base64

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)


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

def render_hero():
    image_path = Path("assets/car_hero.png")

    image_base64 = base64.b64encode(
        image_path.read_bytes()
    ).decode("utf-8")

    st.markdown(
        f"""
        <div class="hero-banner" style="
            background-image:
                linear-gradient(
                    90deg,
                    rgba(0,0,0,0.65),
                    transparent
                ),
                url('data:image/png;base64,{image_base64}');
            background-size: cover;
            background-position: center top;
            min-height: 480px;
            border-radius: 18px;
            display: flex;
            align-items: center;
            padding: 5%;
        ">
            <div style="max-width: 480px;">
                <h1 style="
                    font-size: clamp(32px, 4vw, 64px);
                    color: #F3E9DC;
                    line-height: 1.1;
                ">
                    What's your car worth?
                </h1>
                <p style="
                    font-size: 19px;
                    color: #F3E9DC;
                ">
                    Get a quick estimate for the Polish
                    used car market.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )




st.markdown("""
<style>

.st-key-vehicle_selection {
    background-color: #211B18;
    border-radius: 18px;
    padding: 20px;
    margin-top: 12px;
}

.st-key-vehicle_details {
    background-color: #211B18;
    border-radius: 18px;
    padding: 28px;
    max-width: 1050px;
    margin: 25px auto;
}

button[kind="primary"]:not(:disabled) {
    background-color: #D7B77F !important;
    color: #211B18 !important;
    border-color: #D7B77F !important;
}

button[kind="primary"]:not(:disabled) p {
    color: #211B18 !important;
    font-weight: 600;
}

.price-result {
    background: linear-gradient(135deg, #171411, #2C231B);
    border: 1px solid #D7B77F;
    border-radius: 16px;
    padding: 28px;
    margin-top: 16px;
    text-align: center;
}

.price-label {
    color: #F3E9DC;
    font-size: 18px;
}

.price-value {
    color: #D7B77F;
    font-size: clamp(32px, 5vw, 56px);
    font-weight: 700;
    margin: 12px 0;
}

.price-note {
    color: #B5A99A;
    font-size: 14px;
}

@media (max-width: 640px) {

    .hero-banner {
        min-height: 340px !important;
        background-position: 85% center !important;
        padding: 20px !important;
        align-items: flex-end !important;
        box-shadow: inset 0 -160px 110px -60px rgba(0,0,0,0.9);
    }

    .hero-banner h1 {
        font-size: 30px !important;
    }

    .hero-banner p {
        font-size: 16px !important;
    }

    .st-key-vehicle_selection,
    .st-key-vehicle_details {
        padding: 16px !important;
    }

    .price-result {
        padding: 20px;
    }

}

</style>
""", unsafe_allow_html=True)

if "step" not in st.session_state:
    st.session_state.step = 1

if st.session_state.step == 1:

    render_hero()

    with st.container(
        border=True,
        key="vehicle_selection"
    ):
        title_col, step_col = st.columns(
            [3, 1],
            vertical_alignment="center"
        )

        with title_col:
            st.subheader("Let's start with your car")

        with step_col:
            st.markdown("""
                <p style="
                    text-align: right;
                    color: #D7B77F;
                ">
                    Step 1 of 2
                </p>
            """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(
            [1, 1, 0.7],
            vertical_alignment="bottom"
        )

        with col1:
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

        with col2:
            available_models = car_options.get(
                selected_make, []
            )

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

        with col3:
            if st.button(
                "Continue",
                type="primary",
                width="stretch",
                disabled=selected_make is None
                or selected_model is None
            ):
                st.session_state.car_make = selected_make
                st.session_state.car_model = selected_model

                st.session_state.step = 2
                st.rerun()

else:
    selected_make = st.session_state.car_make
    selected_model = st.session_state.car_model

    with st.container(border=True, key="vehicle_details"):

        title_col, step_col = st.columns(
            [3, 1],
            vertical_alignment="center"
        )

        with title_col:
            st.subheader("Tell us about your car")
            st.write(f"**{selected_make} {selected_model}**")

        with step_col:
            st.markdown("""
                <p style="text-align: right; color: #D7B77F;">
                    Step 2 of 2
                </p>
            """, unsafe_allow_html=True)

        st.divider()

        encoder = model.named_steps["preprocessor"].named_transformers_["cat"]

        category_options = dict(zip(
            encoder.feature_names_in_,
            encoder.categories_
        ))

        fuel_type = st.selectbox(
            "Fuel Type",
            category_options["fuel_type"],
            index=None,
            placeholder="Select fuel type",
            key="detail_fuel"
        )

        with st.form("vehicle_form", border=False, enter_to_submit=False):

            col1, col2 = st.columns(2)

            with col1:
                year_input = st.text_input(
                    "Production Year",
                    placeholder="e.g. 2020",
                    key = "detail_year"
                )

                power_input = st.text_input(
                    "Power (HP)",
                    placeholder="e.g. 150",
                    key = "detail_power"
                )

                transmission = st.selectbox(
                    "Transmission",
                    category_options["transmission"],
                    index=None,
                    placeholder="Select transmission",
                    key="detail_transmission"
                )

            with col2:
                mileage_input = st.text_input(
                    "Mileage (km)",
                    placeholder="e.g. 125000",
                    key= "detail_mileage"
                )

                if fuel_type == "Electric":
                    engine_input = st.text_input(
                        "Engine Capacity (cc)",
                        value="0",
                        disabled=True,
                        key="electric_engine"
                    )
                else:
                    engine_input = st.text_input(
                        "Engine Capacity (cc)",
                        placeholder="e.g. 1968",
                        key="detail_engine"
                    )

                body_type = st.selectbox(
                    "Body Type",
                    category_options["body_type"],
                    index=None,
                    placeholder="Select body type",
                    key= "detail_body"
                )

            back_col, predict_col = st.columns([1, 3])

            with back_col:
                back_clicked = st.form_submit_button(
                    "Back",
                    width="stretch"
                )

            with predict_col:
                predict_clicked = st.form_submit_button(
                    "Predict Price",
                    type="primary",
                    width="stretch"
                )

        if back_clicked:
            st.session_state.step = 1
            st.rerun()

        if predict_clicked:

            errors = []

            if fuel_type is None:
                errors.append("Please select a fuel type.")

            if transmission is None:
                errors.append("Please select a transmission.")

            if body_type is None:
                errors.append("Please select a body type.")


            def validate_number(raw_value, name, minimum, maximum):

                if not raw_value.strip():
                    errors.append(f"{name} is required.")
                    return None

                try:
                    value = int(raw_value)

                except ValueError:
                    errors.append(f"{name} must be a whole number.")
                    return None

                if not minimum <= value <= maximum:
                    errors.append(
                        f"{name} must be between {minimum:,} and {maximum:,}."
                    )
                    return None

                return value


            year = validate_number(
                year_input, "Production year", 1950, 2026
            )

            mileage_km = validate_number(
                mileage_input, "Mileage", 0, 1000000
            )

            power_hp = validate_number(
                power_input, "Power", 30, 1000
            )

            if fuel_type == "Electric":
                engine_capacity = 0

            else:
                min_capacity = 0 if fuel_type == "Hydrogen" else 1

                engine_capacity = validate_number(
                    engine_input, "Engine capacity", min_capacity, 8382
                )

            if errors:

                fields = {
                    "detail_fuel": fuel_type,
                    "detail_year": year,
                    "detail_mileage": mileage_km,
                    "detail_power": power_hp,
                    "detail_engine": engine_capacity,
                    "detail_transmission": transmission,
                    "detail_body": body_type
                }

                for field, value in fields.items():

                    if value is None:
                        st.html(f"""
                        <style>
                        .st-key-{field} [data-testid="stTextInputRootElement"],
                        .st-key-{field} [data-baseweb="select"] > div,
                        .st-key-{field} [role="combobox"] {{
                            border-color: #E88990 !important;
                            outline: 1px solid #E88990 !important;
                            background-color: #3F2024 !important;
                        }}

                        .st-key-{field} [data-testid="stTextInputField"] {{
                            color: #E88990 !important;
                        }}
                        </style>
                        """)

                st.error(
                    "Please correct the following errors:\n\n"
                    + "\n".join(f"- {error}" for error in errors)
                )

                st.stop()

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
                st.html(f"""
                    <div class="price-result">
                        <p class="price-label">
                            Estimated listing price
                        </p>
                        <p class="price-value">
                            {predicted_price:,.0f} PLN
                        </p>
                        <p class="price-note">
                            Based on historical Polish car listings.
                            Actual sale prices may differ.
                        </p>
                    </div>
                """)

            else:
                st.error("Unable to generate a valid price estimate.")
