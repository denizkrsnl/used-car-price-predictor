import pandas as pd
import joblib

model = joblib.load("models/car_price_model.joblib")

car = pd.DataFrame([{
    "make": "Volkswagen",
    "model": "Golf",
    "year": 2018,
    "mileage_km": 125000,
    "power_hp": 150,
    "engine_capacity": 1968,
    "fuel_type": "Diesel",
    "transmission": "Manual",
    "body_type": "Compact"
}])

car["vehicle_age"] = 2026 - car["year"]

car["annual_mileage"] = (car["mileage_km"] / car["vehicle_age"].clip(lower=1))

encoder = model.named_steps["preprocessor"].named_transformers_["cat"]

print("\nCategory Validation:")

for column, categories in zip(
    encoder.feature_names_in_,
    encoder.categories_
):
    value = car[column].iloc[0]

    if value in categories:
        print(column, ":", value, "- Valid")
    else:
        print(column, ":", value, "- Unknown")
        print("Available categories:", categories)

predicted_price = model.predict(car)[0]

print("\nEstimated Car Price:")
print(f"{predicted_price:.2f} PLN")


