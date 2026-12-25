# Used Car Price Predictor

[🚀 Try the Live Application](https://carvalue-pl.streamlit.app/)

A machine learning project that estimates used car listing prices
in the Polish automotive market based on vehicle characteristics.

The project includes an end-to-end machine learning workflow and
an interactive web application built with Streamlit.

## Project Overview

The goal of this project is to build a reliable regression model
for estimating used car prices in PLN.

The project covers:

- Data cleaning and preprocessing
- Exploratory data analysis
- Feature engineering
- Model training and comparison
- Hyperparameter tuning
- Model evaluation
- Interactive web application development

## Dataset

The dataset was obtained from Hugging Face and contains used car
listings collected from Otomoto, a Polish automotive marketplace.

- Original records: 290,623
- Records after preprocessing: 281,676
- Supported car brands: 138
- Target variable: Listing price (PLN)

Source: [Poland Used Car Market Dataset](https://huggingface.co/datasets/KTHESAT/poland-used-car-market-otomoto)

Dataset published by AutoMarketAPI (KTHESAT STUDIO)
under the CC BY 4.0 license. The data was cleaned and
transformed for this project.

## Feature Engineering

The model uses vehicle characteristics such as:

- Brand and model
- Vehicle age
- Mileage
- Annual mileage
- Engine power
- Engine capacity
- Fuel type
- Transmission
- Body type

Categorical features are processed using One-Hot Encoding.

## Machine Learning Models

Several regression models were trained and compared:

- Dummy Regressor (Baseline)
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

After model comparison and hyperparameter tuning,
XGBoost was selected as the final model.

## Final Model Performance

The final model was evaluated on a held-out test set.

| Metric | Result |
| --- | ---: |
| MAE | 12,219.43 PLN |
| RMSE | 32,768.72 PLN |
| R² Score | 0.906 |
| Median Absolute Error | 5,853.79 PLN |
| Predictions within 10,000 PLN error | 67.82% |

## Web Application

The Streamlit application allows users to estimate a vehicle's
listing price through a simple two-step interface.

Main features:

- Searchable brand and model selection
- Dynamic model filtering
- Input validation and error highlighting
- Electric vehicle support
- Responsive desktop and mobile layouts
- Instant price estimation in PLN

## Application Preview

### Home Page

![Home Page](assets/screenshots/home.png)

### Price Prediction

![Price Prediction](assets/screenshots/prediction.png)

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Git and GitHub

## Running Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Make sure the trained model is available at:

`models/car_price_model.joblib`

Start the application:

```bash
python -m streamlit run app.py
```

## Limitations

The model is trained on historical car listings rather than
actual transaction prices.

Predictions may be less reliable for rare or luxury vehicles.
The application does not use real-time market data.

## Author

Deniz Kirsanli

Computer Science student interested in Artificial Intelligence
and Machine Learning.