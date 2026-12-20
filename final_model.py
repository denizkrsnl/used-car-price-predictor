import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
import joblib
from pathlib import Path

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

final_model = Pipeline([
    ("preprocessor", preprocessor),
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

print("\nTraining Final XGBoost Model...")
final_model.fit(X_train, y_train)
print("Model Training Completed.")

test_predictions = final_model.predict(X_test)
test_mae = mean_absolute_error(y_test, test_predictions)
test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
test_r2 = r2_score(y_test, test_predictions)

print("\nFinal Model Test Results:")
print("MAE:", round(test_mae, 2))
print("RMSE:", round(test_rmse, 2))
print("R2 Score:", round(test_r2, 4))

absolute_errors = np.abs(y_test.to_numpy() - test_predictions)

print("\nError Analysis:")

print("Median Absolute Error:", round(np.median(absolute_errors), 2))
print("Maximum Absolute Error:", round(np.max(absolute_errors), 2))

print("90th Percentile Error:", round(np.percentile(absolute_errors, 90), 2))

print("Predictions within 10000 PLN error (%):",  round(np.mean(absolute_errors <= 10000) * 100, 2))

print("Negative Price Predictions:", np.sum(test_predictions < 0))

#top5 cars with most error
error_analysis = X_test.copy()

error_analysis["actual_price"] = y_test.to_numpy()
error_analysis["predicted_price"] = test_predictions
error_analysis["absolute_error"] = absolute_errors

worst_predictions = error_analysis.sort_values(by="absolute_error", ascending=False).head(5)

print("\nWorst 5 Predictions:")

print(worst_predictions[[
    "make",
    "model",
    "vehicle_age",
    "mileage_km",
    "actual_price",
    "predicted_price",
    "absolute_error",
]].round(2).to_string(index=False))

model_path = Path("models/car_price_model.joblib")

model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(final_model, model_path)

print("\nModel saved!!")
print("Model path:", model_path)
print("Model size (mb):", round(model_path.stat().st_size / 1024**2, 2))
