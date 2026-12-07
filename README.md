# Metro Interstate Traffic Volume Forecast

This project builds a machine learning regression pipeline to predict hourly interstate traffic volume based on temporal features and weather conditions using the **Metro Interstate Traffic Volume** dataset.

## Overview & Methodology

1. **Feature Engineering:**
   - Extracted time-based predictors (`hour`, `day_of_week`, and `month`) from the raw `date_time` timestamp.
   - Removed redundant columns (`date_time`, `holiday`).

2. **Preprocessing Pipeline (`Scikit-Learn`):**
   - **Numerical Features:** Imputed missing values using the median and standardized scales with `StandardScaler`.
   - **Categorical Features:** Imputed missing values using the most frequent category and applied `OneHotEncoder`.
   - Combined transformations cleanly using `ColumnTransformer`.

3. **Modeling & Evaluation:**
   - Trained a **K-Nearest Neighbors Regressor (`KNeighborsRegressor`, $k=5$)** bundled inside a unified `Pipeline`.
   - Evaluated model performance on an 80/20 train-test split using **$R^2$ Score** and **Mean Absolute Error (MAE)**.

## Tech Stack
- **Language:** Python
- **Libraries:** Pandas, Scikit-Learn

## Files
- `traffic_volume_knn_regression.ipynb`: Complete Jupyter Notebook containing data preprocessing, pipeline construction, model training, and evaluation.
