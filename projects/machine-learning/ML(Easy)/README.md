# Bike Demand Regression

## Project Overview

This project develops a machine learning model to predict hourly bike rental demand using the UCI Bike Sharing Dataset.

The objective is to forecast the total number of bike rentals (`cnt`) for each hour so that a bike-sharing operator can plan vehicle availability and distribution efficiently.

**Best-performing model:** Tuned XGBoost  
**Chronological test RMSE:** 80.46 bikes/hour  
**Chronological test MAE:** 55.37 bikes/hour  
**Chronological test R²:** 0.8668

---

## Dataset

**Source:** UCI Bike Sharing Dataset – `hour.csv`

- Total records: 17,379
- Time period: January 2011 – December 2012
- Data frequency: Hourly
- Target variable: `cnt` (total bike rentals)

### Features Used

- `season`
- `yr`
- `mnth`
- `hr`
- `holiday`
- `weekday`
- `workingday`
- `weathersit`
- `temp`
- `atemp`
- `hum`
- `windspeed`

### Data Leakage Prevention

The columns `casual` and `registered` were removed because:

`cnt = casual + registered`

Including these columns would allow the model to indirectly access the target value.

The columns `instant` and `dteday` were also excluded from the model features.

---

## Project Structure

```text
ML(Easy)/
│
├── data/
│   └── hour.csv
│
├── models/
│   └── xgboost_tuned.pkl
│
├── outputs/
│   ├── plots/
│   │   ├── actual_vs_predicted.png
│   │   ├── residuals_by_hour.png
│   │   └── residuals_over_time.png
│   ├── time_based_model_comparison.csv
│   ├── random_split_model_comparison.csv
│   └── tuning_results.csv
│
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── train_models.py
│   ├── evaluation.py
│   ├── tuning.py
│   ├── random_split.py
│   └── visualization.py
│
├── README.md
└── requirements.txt
```

---

## Data Preprocessing

The following preprocessing operations were performed:

1. Loaded the hourly bike-sharing dataset using Pandas.
2. Converted `dteday` into datetime format.
3. Sorted records by date and hour.
4. Separated input features and target variable.
5. Removed leakage-related columns.
6. Applied One-Hot Encoding to categorical features.
7. Applied StandardScaler to numerical features.

### Feature Encoding

**Categorical features:**
- Hour
- Month
- Weekday
- Season
- Weather situation

**Numerical features:**
- Year
- Holiday
- Working day
- Temperature
- Feels-like temperature
- Humidity
- Windspeed

The original 12 input features were transformed into 58 encoded features.

---

## Models Implemented

Seven regression approaches were evaluated:

1. Mean Baseline
2. Linear Regression
3. Ridge Regression
4. Lasso Regression
5. Decision Tree Regressor
6. Random Forest Regressor
7. XGBoost Regressor

### Chronological Split Results

The first 80% of records were used for training and the remaining 20% for testing.

| Model | Train RMSE | Test RMSE | Test R² |
|---|---:|---:|---:|
| XGBoost | 45.93 | 91.50 | 0.8278 |
| Random Forest | 52.50 | 100.96 | 0.7903 |
| Decision Tree | 60.18 | 113.28 | 0.7360 |
| Linear Regression | 93.06 | 133.84 | 0.6315 |
| Lasso | 93.06 | 133.89 | 0.6313 |
| Ridge | 93.06 | 133.91 | 0.6311 |
| Mean Baseline | 166.95 | 232.61 | -0.1130 |

XGBoost initially achieved the lowest test RMSE.

### Hyperparameter Tuning

`TimeSeriesSplit` with five folds was used for cross-validation.

GridSearchCV was applied to Ridge, Lasso, Decision Tree, Random Forest and XGBoost.

### Best Hyperparameters

**XGBoost:**
- `n_estimators = 200`
- `learning_rate = 0.1`
- `max_depth = 6`

**Random Forest:**
- `n_estimators = 100`
- `max_depth = 15`
- `min_samples_leaf = 1`

**Decision Tree:**
- `max_depth = 15`
- `min_samples_split = 20`

**Lasso:**
- `alpha = 0.001`

**Ridge:**
- `alpha = 0.1`

### Tuning Results

| Model | Best CV RMSE | Test RMSE |
|---|---:|---:|
| XGBoost | 81.08 | **80.46** |
| Random Forest | 96.05 | 100.96 |
| Decision Tree | 115.00 | 111.34 |
| Lasso | 108.46 | 133.84 |
| Ridge | 108.77 | 133.84 |

Tuning improved XGBoost test RMSE from 91.50 to 80.46 bikes/hour, an improvement of approximately 12.1%.

---

## Final Tuned XGBoost Evaluation

The final tuned XGBoost model was evaluated on the chronological test set.

| Metric | Result |
|---|---:|
| MSE | 6474.15 (approximately) |
| RMSE | **80.46** |
| MAE | **55.37** |
| R² | **0.8668** |

### Metric Interpretation

- **RMSE:** The square root of the average squared prediction error. The model's RMSE is approximately 80.46 bikes per hour.
- **MAE:** The average absolute prediction error is approximately 55.37 bikes per hour.
- **R²:** The model explains approximately 86.68% of the variation in bike rental demand in the chronological test set.

---

## Random Split Experiment

A second experiment was performed using an 80:20 random train-test split with `random_state=42`.

### Random Split Results

| Model | Train RMSE | Test RMSE | Test R² |
|---|---:|---:|---:|
| XGBoost | 48.77 | **54.67** | 0.9056 |
| Random Forest | 55.34 | 64.83 | 0.8673 |
| Decision Tree | 63.98 | 79.16 | 0.8021 |
| Lasso | 101.92 | 100.40 | 0.6816 |
| Ridge | 101.92 | 100.43 | 0.6815 |
| Linear Regression | 101.92 | 100.45 | 0.6814 |
| Mean Baseline | 182.21 | 178.03 | -0.0010 |

The random split produced a lower XGBoost test RMSE of 54.67 compared with 80.46 for the tuned chronological split.

### Why Do the Results Differ?

Random splitting distributes records from different dates across the training and testing sets. This makes it easier for the model to encounter similar seasonal and hourly patterns during training.

Chronological splitting evaluates the model on later periods that it has not previously seen.

Therefore, chronological evaluation provides a more realistic assessment of future demand forecasting. The random split score should not be treated as the expected performance on genuinely future data.

---

## Residual Analysis

Residuals were calculated using:

`Residual = Actual Rentals - Predicted Rentals`

- Positive residual: The model underpredicts demand.
- Negative residual: The model overpredicts demand.
- Residual close to zero: The prediction is accurate.

Three visualizations were generated:

1. `actual_vs_predicted.png` – compares actual rental counts with predicted values.
2. `residuals_by_hour.png` – displays the distribution of prediction errors across the 24 hours.
3. `residuals_over_time.png` – shows how prediction errors vary across the chronological test period.

### Hourly Mean Absolute Error

| Hour | MAE (bikes) |
|---:|---:|
| 0 | 21.56 |
| 1 | 19.05 |
| 2 | 14.27 |
| 3 | 9.19 |
| 4 | 6.08 |
| 5 | 12.52 |
| 6 | 26.08 |
| 7 | 91.87 |
| 8 | 110.66 |
| 9 | 64.52 |
| 10 | 47.92 |
| 11 | 59.00 |
| 12 | 70.09 |
| 13 | 65.52 |
| 14 | 69.29 |
| 15 | 68.13 |
| 16 | 93.52 |
| 17 | 116.23 |
| 18 | 106.63 |
| 19 | 82.87 |
| 20 | 61.72 |
| 21 | 45.83 |
| 22 | 35.16 |
| 23 | 27.66 |

### Difficult Prediction Hours

The model has the highest prediction errors during:

- **17:00:** 116.23 bikes
- **08:00:** 110.66 bikes
- **18:00:** 106.63 bikes
- **16:00:** 93.52 bikes
- **07:00:** 91.87 bikes

These hours correspond to morning and evening commuting periods, when demand can change sharply.

The lowest prediction errors occur during:

- **04:00:** 6.08 bikes
- **03:00:** 9.19 bikes
- **05:00:** 12.52 bikes
- **02:00:** 14.27 bikes

These hours generally have lower rental demand, making the predictions easier.

The hourly MAE values indicate where prediction errors are largest, but do not by themselves establish whether the model consistently overpredicts or underpredicts at those hours.

---

## Model Comparison and Final Decision

XGBoost performed better than the linear models and individual tree models in the chronological evaluation.

Tree-based ensemble models can capture nonlinear relationships and interactions between features such as hour, weather, season and temperature.

Linear Regression, Ridge and Lasso assume a linear relationship between the input features and the target. Regularization reduces coefficient magnitude but does not fundamentally change this linear structure.

Decision Trees can capture nonlinear patterns but may overfit. Random Forest reduces variance by combining multiple trees, while XGBoost builds trees sequentially to improve previous predictions.

### Why XGBoost Was Selected

1. It achieved the lowest chronological test RMSE.
2. Hyperparameter tuning improved its performance.
3. Its chronological test R² reached 0.8668.
4. It outperformed the other evaluated models on the chronological test set.

**Final selected model: Tuned XGBoost**

**Final chronological test RMSE: 80.46 bikes/hour**

The model is a promising candidate for hourly demand forecasting. Its larger errors during commuting hours indicate that peak-hour predictions could benefit from further improvement.

---

## How to Run the Project

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Inspect the Dataset

```powershell
python -m src.data_loading
```

### 3. Preprocess the Data

```powershell
python -m src.preprocessing
```

### 4. Train and Evaluate Models

```powershell
python -m src.evaluation
```

### 5. Tune Hyperparameters

```powershell
python -m src.tuning
```

### 6. Run Random Split Evaluation

```powershell
python -m src.random_split
```

### 7. Generate Visualizations

```powershell
python -m src.visualization
```

---

## Conclusion

This project implemented an end-to-end bike demand regression workflow involving data loading, preprocessing, model training, evaluation, hyperparameter tuning and residual analysis.

Seven regression models were compared using chronological and random train-test splits.

Tuned XGBoost achieved the best chronological test performance with an RMSE of 80.46 bikes/hour, MAE of 55.37 bikes/hour and R² of 0.8668.

The hourly residual analysis identified morning and evening commuting periods as the most difficult hours to predict. These findings can help guide future improvements in demand forecasting and bike distribution planning.