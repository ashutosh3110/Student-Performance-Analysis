import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("../data/raw/student-mat.csv", sep=";")

print("Dataset loaded successfully!")

print("\nOriginal Dataset Shape:")
print(df.shape)

print("\nOriginal Columns:")
print(df.columns.tolist())

# Remove previous exam grades
df = df.drop(columns=["G1", "G2"])

# Separate features and target
X = df.drop(columns=["G3"])
y = df["G3"]

print("\nFeatures Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

print("\nFeature Columns:")
print(X.columns.tolist())

print("\nTarget Variable:")
print(y.head())

# Identify Numerical and Categorical Features

numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nTotal Numerical Features:", len(numerical_features))

print("\nCategorical Features:")
print(categorical_features)

print("\nTotal Categorical Features:", len(categorical_features))

# Train-Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n--- Train-Test Split Results ---")

print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)

print("y_train Shape:", y_train.shape)
print("y_test Shape:", y_test.shape)



# ==================================
# Categorical Encoding
# ==================================

# ==================================
# Encoding + Feature Scaling
# ==================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

# Fit on training data and transform it
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data using training data's learned parameters
X_test_processed = preprocessor.transform(X_test)

print("\n--- Preprocessing Results ---")

print("Training Data Shape:", X_train_processed.shape)
print("Testing Data Shape:", X_test_processed.shape)

# ==================================
# Save Processed Data
# ==================================

import os

os.makedirs("../data/processed", exist_ok=True)

np.save("../data/processed/X_train.npy", X_train_processed)
np.save("../data/processed/X_test.npy", X_test_processed)
np.save("../data/processed/y_train.npy", y_train.to_numpy())
np.save("../data/processed/y_test.npy", y_test.to_numpy())

print("\nProcessed datasets saved successfully!")

# Save processed feature names

feature_names = preprocessor.get_feature_names_out()

np.save(
    "../data/processed/feature_names.npy",
    feature_names
)

print("Feature names saved successfully!")

# ================= SAVE PREPROCESSOR =================

import joblib
import os

os.makedirs("../outputs/models", exist_ok=True)

joblib.dump(
    preprocessor,
    "../outputs/models/preprocessor.pkl"
)

print("Preprocessor saved successfully!")