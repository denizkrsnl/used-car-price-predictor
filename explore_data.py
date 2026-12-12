import pandas as pd
from narwhals.stable.v1.selectors import categorical

df = pd.read_parquet('data/raw/poland_used_cars_otomoto_290k.parquet')

print("Dataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

selected_columns =[
    "make",
    "model",
    "year",
    "mileage_km",
    "power_hp",
    "engine_capacity",
    "fuel_type",
    "transmission",
    "body_type",
    "price_pln"
]
selected_df = df[selected_columns].copy()

print("\nSelected columns:")
print(selected_df.head().to_string())

print("\nSelected dataset shape:")
print(selected_df.shape)

print("\nMissing values:")
print(selected_df.isnull().sum())

print("\nMissing values percantage:")
print((selected_df.isnull().mean() * 100).round(2))

print("\nRows with missing values:")
print(selected_df.isnull().any(axis=1).sum())

print("\nMissing engine capacity by fuel type:")
print(selected_df[selected_df["engine_capacity"].isnull()]["fuel_type"].value_counts())

print("\nMissing engine power by fuel type:")
print(selected_df[selected_df["power_hp"].isnull()]["fuel_type"].value_counts())

electric_mask = (
(selected_df["fuel_type"] == "Elektryczny") &
(selected_df["engine_capacity"].isnull())
)
selected_df.loc[electric_mask, "engine_capacity"] = 0

print("\nUpdated electric vehicles:")
print(electric_mask.sum())

print("\nRemaining missing values:")
print(selected_df.isnull().sum())

rows_before = len(selected_df)
selected_df = selected_df.dropna()
rows_after = len(selected_df)
print("\nRemoved rows:")
print(rows_before - rows_after)

print("\nDataset shape after cleaning:")
print(selected_df.shape)

print("\nRemaning missing values:")
print(selected_df.isnull().sum())

print("\nDuplicate rows:")
print(selected_df.duplicated().sum())

print("\nDuplicate listing IDs:")
print(df["id"].duplicated().sum())

print("\nDuplicate row percentage:")
print(round(selected_df.duplicated().mean() * 100, 2))

vin = df.loc[selected_df.index, "vin"]
vin= vin.str.strip().str.upper()
valid_vin = vin[vin.str.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", na=False)]

print("\nValid VIN count:")
print(len(valid_vin))

print("\nDuplicate VIN count:")
print(valid_vin.duplicated().sum())

print("\nMissing VIN values:")
print(vin.isnull().sum())
print("\nMost common VIN values:")
print(vin.value_counts(dropna=False).head(10))

rows_before = len(selected_df)
selected_df = selected_df.drop_duplicates()

print("\nRemoved duplicate rows:")
print(rows_before - len(selected_df))
print("\nDataset shape after cleaning:")
print(selected_df.shape)
print("\nRemaining duplicate rows:")
print(selected_df.duplicated().sum())

numerical_columns = [
    "year",
    "mileage_km",
    "power_hp",
    "engine_capacity",
    "price_pln"
]
print("\nNumerical data statistics:")
print(selected_df[numerical_columns].describe().to_string())

print("\nSuspicious values:")

print("Year below 1950:",(selected_df["year"] < 1950).sum())
print("Year above 2026:",(selected_df["year"] > 2026).sum())
print("Mileage above 1000000:",(selected_df["mileage_km"] > 1000000).sum())
print("Power below 30 HP:",(selected_df["power_hp"] < 30).sum())
print("Power above 1000 HP:",(selected_df["power_hp"] > 1000).sum())
print("Price below 1000 PLN:",(selected_df["price_pln"] < 1000).sum())
print("Price above 1000000 PLN:", (selected_df["price_pln"] > 1000000).sum())

print("\nCars with unusually high power:")
print(selected_df[selected_df["power_hp"] > 1000]
      .sort_values("power_hp", ascending=False)
      .head(10).to_string())

print("\nCars with unusually low power:")
print(selected_df[selected_df["power_hp"] < 30]
      .sort_values("power_hp")
      .head(10).to_string())

print("\nCars with unusually low prices:")
print(selected_df[selected_df["price_pln"] < 1000]
      .sort_values("price_pln")
      .head(10).to_string())

rows_before = len(selected_df)
selected_df = selected_df[
    (selected_df["year"].between(1950,2026)) &
    (selected_df["mileage_km"].between(0,1000000)) &
    (selected_df["power_hp"].between(30,1000)) &
    (selected_df["price_pln"] >=1000)
].copy()

print("\nRemoved suspicious rows:")
print(rows_before - len(selected_df))
print("\nDataset shape after cleaning:")
print(selected_df.shape)

print("\nZero engine capacity by fuel type:")
print(selected_df[selected_df["engine_capacity"] == 0]
      ["fuel_type"].value_counts())

print("\nCars with engine capacity above 8000:")
print(selected_df[selected_df["engine_capacity"] > 8000]
      .to_string())

rows_before = len(selected_df)

invalid_engine = (
    (selected_df["engine_capacity"] > 8000) &
    (selected_df["fuel_type"] == "Diesel")
)

selected_df = selected_df[~invalid_engine].copy()

print("\nRemoved suspicious engine records:")
print(rows_before - len(selected_df))

print("\nDataset shape:")
print(selected_df.shape)

categorical_columns = [
    "make",
    "model",
    "fuel_type",
    "transmission",
    "body_type"
]

print("\nNumber of unique categories:")
print(selected_df[categorical_columns].nunique())

print("\nTop 15 car brands:")
print(selected_df["make"].value_counts().head(15))

print("\nFuel types:")
print(selected_df["fuel_type"].value_counts())

print("\nTransmission types:")
print(selected_df["transmission"].value_counts())

print("\nEmpty categorical values:")

for column in categorical_columns:
    empty_count = selected_df[column].str.strip().eq("").sum()
    print(column, ":", empty_count)

rows_before = len(selected_df)

for column in categorical_columns:
    selected_df[column] = selected_df[column].str.strip()

selected_df = selected_df[
    (selected_df["model"] != "") &
    (selected_df["transmission"] != "")
].copy()

selected_df["body_type"] = selected_df["body_type"].replace("", "Unknown")

print("\nRemoved rows:")
print(rows_before - len(selected_df))

print("\nUnknown body types:")
print((selected_df["body_type"] == "Unknown").sum())

print("\nRemaining empty categorical values:")

for column in categorical_columns:
    print(column, ":", selected_df[column].eq("").sum())

print("\nDataset shape:")
print(selected_df.shape)

fuel_mapping = {
    "Benzyna": "Petrol",
    "Diesel": "Diesel",
    "Hybryda": "Hybrid",
    "Hybryda Plug-in": "Plug-in Hybrid",
    "Benzyna+LPG": "Petrol + LPG",
    "Elektryczny": "Electric",
    "Benzyna+CNG": "Petrol + CNG",
    "Wodór": "Hydrogen",
    "Etanol": "Ethanol"
}
transmission_mapping = {
    "Automatyczna": "Automatic",
    "Manualna": "Manual"
}
selected_df["fuel_type"] = selected_df["fuel_type"].replace(fuel_mapping)
selected_df["transmission"] = selected_df["transmission"].replace(transmission_mapping)

print("\nUpdated fuel types:")
print(selected_df["fuel_type"].value_counts())

print("\nUpdated transmission types:")
print(selected_df["transmission"].value_counts())

print("\nBody types:")
print(selected_df["body_type"].value_counts())

body_mapping = {
    "Kombi": "Estate",
    "Kompakt": "Compact",
    "Auta miejskie": "City Car",
    "Auta małe": "Small Car",
    "Kabriolet": "Convertible",
    "Furgon (blaszak)": "Panel Van",
    "Inne": "Other",
    "Pick-up": "Pickup"
}

selected_df["body_type"] = selected_df["body_type"].replace(body_mapping)

print("\nUpdated body types:")
print(selected_df["body_type"].value_counts())

print("\nDataset shape:")
print(selected_df.shape)

print("\nFinal dataset shape:")
print(selected_df.shape)

print("\nTotal missing values:")
print(selected_df.isnull().sum().sum())

print("\nTotal duplicate rows:")
print(selected_df.duplicated().sum())

print("\nTotal empty categorical values:")
print(selected_df[categorical_columns].eq("").sum().sum())

print("\nFinal data types:")
print(selected_df.dtypes)

print("\nFinal dataset sample:")
print(selected_df.sample(5, random_state=42).to_string())

from pathlib import Path
Path("data/processed").mkdir(parents=True, exist_ok=True)

selected_df.to_parquet(
    "data/processed/cleaned_cars.parquet",
    index=False
)
print("\nCleaned dataset saved!!")



