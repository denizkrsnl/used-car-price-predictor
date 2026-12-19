import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

df = pd.read_parquet("data/processed/cleaned_cars.parquet")

df["vehicle_age"] = 2026 - df["year"]

df["annual_mileage"] = (
    df["mileage_km"] / df["vehicle_age"].clip(lower=1)
)

X = df.drop(columns=["price_pln", "year"])
y = df["price_pln"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

numerical_columns = [
    "mileage_km",
    "power_hp",
    "engine_capacity",
    "vehicle_age",
    "annual_mileage"
]

categorical_columns = [
    "make",
    "model",
    "fuel_type",
    "transmission",
    "body_type"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        ), categorical_columns)
    ],
    sparse_threshold=1.0
)


tuned_forest = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("regressor", RandomForestRegressor(
        n_estimators=80,
        max_depth=22,
        min_samples_leaf=5,
        max_features=0.5,
        random_state=42,
        n_jobs=2
    ))
])

print("\nTraining Tuned Random Forest...")
tuned_forest.fit(X_fit, y_fit)
print("Model training completed.")

train_predictions = tuned_forest.predict(X_fit)
val_predictions = tuned_forest.predict(X_val)

train_mae = mean_absolute_error(y_fit, train_predictions)
val_mae = mean_absolute_error(y_val, val_predictions)

gap = val_mae - train_mae

print("\nTuned Random Forest Results:")
print("Training MAE:", round(train_mae, 2))
print("Validation MAE:", round(val_mae, 2))
print("Generalization Gap:", round(gap, 2))


tuned_xgb= Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("regressor", XGBRegressor(
        n_estimators=500,
        max_depth=9,
        learning_rate=0.08,
        min_child_weight=1,
        reg_lambda=1,
        subsample=0.9,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=2
    ))
])

print("\nTraining Tuned XGBoost...")
tuned_xgb.fit(X_fit, y_fit)
print("Model Training Completed.")

train_predictions = tuned_xgb.predict(X_fit)
val_predictions = tuned_xgb.predict(X_val)

train_mae = mean_absolute_error(y_fit, train_predictions)
val_mae = mean_absolute_error(y_val, val_predictions)

gap = val_mae - train_mae

print("\nTuned XGBoost Results:")
print("Training MAE:", round(train_mae, 2))
print("Validation MAE:", round(val_mae, 2))
print("Generalization Gap:", round(gap, 2))
