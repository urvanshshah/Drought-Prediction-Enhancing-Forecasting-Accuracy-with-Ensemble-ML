# Drought-Prediction-Enhancing-Forecasting-Accuracy-with-Ensemble-ML
Drought Prediction : Enhancing Forecasting Accuracy with Ensemble ML

Developed a machine learning-based drought severity prediction system for the continental United States, using over 1 million meteorological and soil records spanning 20 years (2000–2020) from the NASA POWER Project and U.S. Drought Monitor.

• Benchmarked 4 regression models : XGBoost (GPU-accelerated), CatBoost, LightGBM, and Decision Tree on 6-level drought severity classification; XGBoost emerged as the best performer with R² of 0.828 (validation) and 0.826 (test), with consistent generalization across all models.
• Engineered temporal features (year, month, day-of-week, day-of-year) from time-series date fields and processed 30–35 meteorological + soil variables (PRECTOT, T2M, QV2M, PS, WS10M, soil moisture) to capture seasonal drought patterns at U.S. county level.
• Addressed class imbalance across 6 drought severity levels (No Drought → Exceptional Drought), applied train-validation-test temporal splits (70/15/15), and conducted hyperparameter tuning via RandomizedSearchCV with cross-validation to prevent overfitting.
• Evaluated models using R², MAE, and RMSE; produced residual analysis plots and true-vs-predicted scatter plots for each model providing interpretable diagnostics for stakeholder decision-making in water resource management.

Tech: Python · XGBoost · CatBoost · LightGBM · scikit-learn · Pandas · NumPy · Matplotlib · GPU Acceleration · Time-Series Feature Engineering · NASA POWER Dataset
