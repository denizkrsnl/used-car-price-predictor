import pandas as pd
from narwhals.stable.v1.selectors import categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from explore_data import categorical_columns, numerical_columns

df = pd.read_parquet("data/processed/cleaned_cars.parquet")

#arac yasi
reference_year=2026

df["vehicle_age"] = reference_year - df["year"]

print("\nVehicle_age statistics:")
print(df["vehicle_age"].describe())

print("\nVehicle age sample:")
print(df[["make","model","year","vehicle_age"]].head(10).to_string())

print("\nDataset shape:")
print(df.shape)

#annual mileage
df["annual_mileage"]= df["mileage_km"]/df["vehicle_age"].clip(lower=1)

print("\nAnnual mileage statistics:")
print(df["annual_mileage"].describe())

print("\nAnnual mileage sample:")
print(df[["make", "model", "vehicle_age", "mileage_km", "annual_mileage"]].head(10).to_string())

print("\nDataset shape:")
print(df.shape)

#guncel kategori sayilari
categorical_columns= ["make","model","fuel_type","transmission","body_type"]

print("\nCategorical feature cardinality:")
print(df[categorical_columns].nunique())

print("\nTotal unique categories:")
print(df[categorical_columns].nunique().sum())

#features and target
X=df.drop(columns=["price_pln", "year"])
y=df["price_pln"]

print("\nFeature columns:")
print(X.columns.tolist())

print("\nFeatures shape:")
print(X.shape)

print("\nTarget shape:")
print(y.shape)

print("\nFeatures sample:")
print(X.head().to_string())

print("\nTarget sample:")
print(y.head())

#train test

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42, shuffle=True)

print("\nTraining features shape:")
print(X_train.shape)

print("\nTesting features shape:")
print(X_test.shape)

print("\nTraning target shape:")
print(y_train.shape)

print("\nTesting target shape:")
print(y_test.shape)

#preprocessing icin categorical verileri sayisal sutulara donusturecez

numerical_columns=[
    "mileage_km",
    "power_hp",
    "engine_capacity",
    "vehicle_age",
    "annual_mileage",
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
        ), categorical_columns)
    ],
    sparse_threshold=1.0
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed training shape:")
print(X_train_processed.shape)

print("\nProcessed testing shape:")
print(X_test_processed.shape)

print("\nProcessed data type:")
print(type(X_train_processed))

print("\nTotal features after preprocessing:")
print(len(preprocessor.get_feature_names_out()))
