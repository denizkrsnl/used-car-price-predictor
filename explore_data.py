import pandas as pd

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
