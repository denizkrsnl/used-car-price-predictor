import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

baseline_model = DummyRegressor(strategy="median") #basit referans tahminleri olusturmak icin kullanilir
baseline_model.fit(X_fit, y_fit)

baseline_predictions = baseline_model.predict(X_val)

baseline_mae = mean_absolute_error(y_val, baseline_predictions)

print("Baseline predicted price:")
print(baseline_predictions[0])

print("\nBaseline MAE:")
print(round(baseline_mae,2))

#linear regression
numerical_columns = [
    "mileage_km",
    "power_hp",
    "engine_capacity",
    "vehicle_age",
    "annual_mileage",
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

#pipeline birden fazla islemi belirli bir sirayla otomatik olarak gerceklestirir
linear_model = Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])

print("\nTraining Linear Regression model...")
linear_model.fit(X_fit, y_fit)
print("Model Traning Completed.")

#prediction part
linear_predictions = linear_model.predict(X_val)

comparison = pd.DataFrame({
    "Actual Price": y_val.values,
    "Predicted Price": linear_predictions
})

comparison["Absolute Error"] = (
    comparison["Actual Price"] - comparison["Predicted Price"]
).abs() #only positive error value

print("\nPrice Predictions:")
print(comparison.head(10).round(2).to_string(index=False))

linear_mae = mean_absolute_error(y_val, linear_predictions)

linear_rmse = np.sqrt(mean_squared_error(y_val, linear_predictions))

linear_r2 = r2_score(y_val, linear_predictions)

print("\nLinear Regression Results:")
print("MAE:",round(linear_mae, 2))
print("RMSE:",round(linear_rmse, 2))
print("R2 Score:",round(linear_r2, 4))

print("\nNegative price predictions:")
print((linear_predictions < 0).sum())

#grafik uzerinden actual ve predicted price comparison
sample_comparison = comparison.sample(n=5000,random_state=42)

plt.figure(figsize=(10,7))

sns.scatterplot(
    data=sample_comparison,
    x="Actual Price",
    y="Predicted Price",
    alpha=0.4,
    s=15
)

max_price = sample_comparison[
    ["Actual Price", "Predicted Price"]
].max().max()

plt.plot(
    [0, max_price],
    [0, max_price],
    color="red",
    linestyle="--",
    label="Perfect Prediction",
)

plt.title("Actual vs Predicted Car Prices")
plt.xlabel("Actual Price (PLN)")
plt.ylabel("Predicted Price (PLN)")
plt.ticklabel_format(style="plain",axis="both")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()