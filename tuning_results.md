# Hyperparameter Tuning

I tested different hyperparameter combinations to improve
the Random Forest and XGBoost models.

## Random Forest

| Trees | Max Depth | Validation MAE (PLN) |
|---|---|---|
| 40 | 18 | 13065.27 |
| 40 | 22 | 12720.14 |
| 80 | 22 | 12684.27 |

## XGBoost

| Experiment | Validation MAE (PLN) |
|---|---|
| Initial model | 14059.86 |
| 500 trees | 13341.44 |
| Max depth 9 | 12537.76 |
| Learning rate 0.05 and 800 trees | 12846.54 |
| Min child weight 3 | 12584.27 |
| Regularization 3 | 12666.49 |
| Subsample 0.9 | 12361.19 |
| Column sample 1.0 | 12492.40 |

## Selected Model

XGBoost achieved the lowest validation MAE.

- Training MAE: 10539.94 PLN
- Validation MAE: 12361.19 PLN
- Generalization Gap: 1821.25 PLN

The validation MAE improved by 12.08% compared
to the initial XGBoost model.

The test dataset was not used during hyperparameter tuning.

## Final Test Results

The selected XGBoost model was trained on 80% of
the dataset and evaluated on the remaining 20%.

| Metric | Result |
|---|---|
| MAE | 12219.43 PLN |
| RMSE | 32768.72 PLN |
| R2 Score | 0.906 |
| Median Absolute Error | 5853.79 PLN |
| Predictions within 10000 PLN error | 67.82% |
| Negative Predictions | 0 |

The model performs well overall but can produce
large errors for rare and expensive luxury cars.