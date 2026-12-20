import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

# Load processed datasets

X_train = np.load("../data/processed/X_train.npy")
X_test = np.load("../data/processed/X_test.npy")

y_train = np.load("../data/processed/y_train.npy")
y_test = np.load("../data/processed/y_test.npy")

print("Datasets loaded successfully!")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# ==================================
# Linear Regression Model
# ==================================

# Create the model
lr_model = LinearRegression()

# Train the model
lr_model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")

# ==================================
# Make Predictions
# ==================================

y_pred = lr_model.predict(X_test)

print("\nPredictions Generated Successfully!")

print("\nFirst 10 Actual Grades:")
print(y_test[:10])

print("\nFirst 10 Predicted Grades:")
print(y_pred[:10])

# ==================================
# Model Evaluation
# ==================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n--- Linear Regression Model Evaluation ---")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# ==================================
# Decision Tree Regressor
# ==================================

dt_model = DecisionTreeRegressor(
    max_depth=4,
    random_state=42
)

# Train the model
dt_model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully!")

# Make predictions
dt_pred = dt_model.predict(X_test)

print("\nFirst 10 Decision Tree Predictions:")
print(dt_pred[:10])

# ==================================
# Decision Tree Evaluation
# ==================================

dt_mae = mean_absolute_error(y_test, dt_pred)

dt_mse = mean_squared_error(y_test, dt_pred)

dt_rmse = np.sqrt(dt_mse)

dt_r2 = r2_score(y_test, dt_pred)

print("\n--- Decision Tree Model Evaluation ---")

print("MAE:", dt_mae)
print("MSE:", dt_mse)
print("RMSE:", dt_rmse)
print("R2 Score:", dt_r2)

# ==================================
# Random Forest Regressor
# ==================================

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")

# Make predictions
rf_pred = rf_model.predict(X_test)

print("\nFirst 10 Random Forest Predictions:")
print(rf_pred[:10])

# ==================================
# Random Forest Evaluation
# ==================================

rf_mae = mean_absolute_error(y_test, rf_pred)

rf_mse = mean_squared_error(y_test, rf_pred)

rf_rmse = np.sqrt(rf_mse)

rf_r2 = r2_score(y_test, rf_pred)

print("\n--- Random Forest Model Evaluation ---")

print("MAE:", rf_mae)
print("MSE:", rf_mse)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

# ==================================
# Overfitting Check - Random Forest
# ==================================

# Predictions on training data
rf_train_pred = rf_model.predict(X_train)

# Training metrics
train_mae = mean_absolute_error(y_train, rf_train_pred)
train_r2 = r2_score(y_train, rf_train_pred)

# Testing metrics
test_mae = mean_absolute_error(y_test, rf_pred)
test_r2 = r2_score(y_test, rf_pred)

print("\n--- Random Forest Overfitting Check ---")

print("\nTraining Performance:")
print("Training MAE:", train_mae)
print("Training R2:", train_r2)

print("\nTesting Performance:")
print("Testing MAE:", test_mae)
print("Testing R2:", test_r2)

# ==================================
# Random Forest Hyperparameter Tuning
# ==================================

rf = RandomForestRegressor(random_state=42)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, 7],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [2, 4],
    "max_features": [0.7, 1.0]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("\n--- Best Random Forest Parameters ---")
print(grid_search.best_params_)

print("\nBest Cross-Validation MAE:")
print(-grid_search.best_score_)

# ==================================
# Best Random Forest Model
# ==================================

best_rf_model = grid_search.best_estimator_

# Predictions on training data
best_rf_train_pred = best_rf_model.predict(X_train)

# Predictions on testing data
best_rf_test_pred = best_rf_model.predict(X_test)


# ==================================
# Evaluate Tuned Model
# ==================================

best_train_mae = mean_absolute_error(
    y_train, best_rf_train_pred
)

best_test_mae = mean_absolute_error(
    y_test, best_rf_test_pred
)

best_train_r2 = r2_score(
    y_train, best_rf_train_pred
)

best_test_r2 = r2_score(
    y_test, best_rf_test_pred
)

best_test_mse = mean_squared_error(
    y_test, best_rf_test_pred
)

best_test_rmse = np.sqrt(best_test_mse)


print("\n--- Tuned Random Forest Evaluation ---")

print("Training MAE:", best_train_mae)
print("Testing MAE:", best_test_mae)

print("Training R2:", best_train_r2)
print("Testing R2:", best_test_r2)

print("Testing MSE:", best_test_mse)
print("Testing RMSE:", best_test_rmse)
# ==================================
# Feature Importance Analysis
# ==================================

feature_names = np.load(
    "../data/processed/feature_names.npy",
    allow_pickle=True
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n--- Top 15 Important Features ---")
print(importance_df.head(15))

import matplotlib.pyplot as plt
import os

# Select top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

# Create output directory
os.makedirs("../outputs/charts", exist_ok=True)

# Create chart
plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Top 15 Important Features - Random Forest")

plt.tight_layout()

# Save chart
plt.savefig(
    "../outputs/charts/random_forest_feature_importance.png"
)

plt.show()

# ================= RESIDUAL ANALYSIS =================

# Calculate residuals
residuals = y_test - rf_pred

print("\n--- Residual Analysis ---")

print("First 10 Actual Values:")
print(y_test[:10])

print("\nFirst 10 Predicted Values:")
print(rf_pred[:10])

print("\nFirst 10 Residuals:")
print(residuals[:10])

print("\nMean Residual:")
print(np.mean(residuals))

print("\nMinimum Residual:")
print(np.min(residuals))

print("\nMaximum Residual:")
print(np.max(residuals))
# ================= ACTUAL VS PREDICTED =================

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    rf_pred,
    alpha=0.7
)

# Perfect prediction reference line
plt.plot(
    [0, 20],
    [0, 20],
    linestyle="--"
)

plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")

plt.title("Actual vs Predicted Grades - Random Forest")

plt.xlim(0, 20)
plt.ylim(0, 20)

plt.tight_layout()

plt.savefig(
    "../outputs/charts/actual_vs_predicted.png"
)

plt.show()

# ================= RESIDUAL DISTRIBUTION =================

plt.figure(figsize=(8, 6))

plt.hist(
    residuals,
    bins=20,
    edgecolor="black"
)

plt.axvline(
    x=0,
    linestyle="--"
)

plt.xlabel("Residuals")
plt.ylabel("Frequency")

plt.title("Residual Distribution - Random Forest")

plt.tight_layout()

plt.savefig(
    "../outputs/charts/residual_distribution.png"
)

plt.show()

# ================= MODEL COMPARISON =================

import pandas as pd

model_comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Tuned Random Forest"
    ],

    "MAE": [
        mean_absolute_error(y_test, y_pred),
        mean_absolute_error(y_test, dt_pred),
        mean_absolute_error(y_test, rf_pred),
        mean_absolute_error(y_test, best_rf_test_pred)
    ],

    "MSE": [
        mean_squared_error(y_test, y_pred),
        mean_squared_error(y_test, dt_pred),
        mean_squared_error(y_test, rf_pred),
        mean_squared_error(y_test, best_rf_test_pred)
    ],

    "RMSE": [
        np.sqrt(mean_squared_error(y_test, y_pred)),
        np.sqrt(mean_squared_error(y_test, dt_pred)),
        np.sqrt(mean_squared_error(y_test, rf_pred)),
        np.sqrt(mean_squared_error(y_test, best_rf_test_pred))
    ],

    "R2 Score": [
        r2_score(y_test, y_pred),
        r2_score(y_test, dt_pred),
        r2_score(y_test, rf_pred),
        r2_score(y_test, best_rf_test_pred)
    ]
})

print("\n--- MODEL COMPARISON ---")
print(model_comparison.round(3))

# Save comparison
model_comparison.to_csv(
    "../outputs/reports/model_comparison.csv",
    index=False
)
# ================= SAVE TRAINED MODEL =================

import joblib
import os

os.makedirs("../outputs/models", exist_ok=True)

joblib.dump(
    rf_model,
    "../outputs/models/random_forest_model.pkl"
)

print("\nRandom Forest model saved successfully!")

# ================= CROSS VALIDATION =================

cv_scores = cross_val_score(
    rf_model,
    X_train,
    y_train,
    cv=5,
    scoring="neg_mean_absolute_error"
)

cv_mae_scores = -cv_scores

print("\n--- CROSS VALIDATION RESULTS ---")

print("Individual MAE Scores:")
print(cv_mae_scores)

print("Average CV MAE:")
print(cv_mae_scores.mean())

print("Standard Deviation:")
print(cv_mae_scores.std())
# ================= BASELINE MODEL =================

dummy_model = DummyRegressor(strategy="mean")

dummy_model.fit(X_train, y_train)

dummy_pred = dummy_model.predict(X_test)

dummy_mae = mean_absolute_error(y_test, dummy_pred)
dummy_rmse = np.sqrt(mean_squared_error(y_test, dummy_pred))
dummy_r2 = r2_score(y_test, dummy_pred)

print("\n--- BASELINE MODEL RESULTS ---")

print("Baseline MAE:", dummy_mae)
print("Baseline RMSE:", dummy_rmse)
print("Baseline R2 Score:", dummy_r2)

print("\n--- RANDOM FOREST VS BASELINE ---")

print("Random Forest MAE:",
      mean_absolute_error(y_test, rf_pred))

print("Baseline MAE:", dummy_mae)

# ==========================================
# PROPER CROSS VALIDATION USING PIPELINE
# ==========================================

# Load original dataset
df = pd.read_csv("../data/raw/student-mat.csv", sep=";")

# Remove G1 and G2
df = df.drop(columns=["G1", "G2"])

# Separate features and target
X = df.drop(columns=["G3"])
y = df["G3"]

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

# Same train-test split as before
from sklearn.model_selection import train_test_split

X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Load saved preprocessor
preprocessor = joblib.load("../outputs/models/preprocessor.pkl")

# Create Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Perform 5-fold cross-validation
cv_scores = cross_val_score(
    pipeline,
    X_train_raw,
    y_train_raw,
    cv=5,
    scoring="neg_mean_absolute_error"
)

cv_mae_scores = -cv_scores

print("\n--- PIPELINE CROSS VALIDATION RESULTS ---")

print("Individual MAE Scores:", cv_mae_scores)

print("Average CV MAE:", cv_mae_scores.mean())

print("Standard Deviation:", cv_mae_scores.std())

# ==========================================
# SAVE COMPLETE ML PIPELINE
# ==========================================

import joblib
import os

# Fit pipeline on complete training dataset
pipeline.fit(X_train_raw, y_train_raw)

# Save complete pipeline
os.makedirs("../outputs/models", exist_ok=True)

joblib.dump(
    pipeline,
    "../outputs/models/student_performance_pipeline.pkl"
)

print("\nComplete ML Pipeline saved successfully!")

