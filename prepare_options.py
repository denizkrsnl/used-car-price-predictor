import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

df = pd.read_parquet(
    "data/processed/cleaned_cars.parquet",
    columns=[
        "make",
        "model",
        "year",
        "mileage_km",
        "power_hp",
        "engine_capacity",
        "fuel_type"
    ]
)

train_cars, _ = train_test_split(
    df, test_size=0.2, random_state=42
)

make_model_options = {}

for make, group in train_cars.groupby("make"):
    make_model_options[make] = sorted(
        group["model"].unique().tolist()
    )

output_path = Path("models/car_options.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        make_model_options,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Car options saved successfully!")
print("Number of brands:", len(make_model_options))

print("\nNumerical Feature Ranges:")

print(train_cars[[
    "year",
    "mileage_km",
    "power_hp",
    "engine_capacity"
]].agg(["min", "max"]))

print("\nFuel Types:")
print(sorted(train_cars["fuel_type"].unique()))