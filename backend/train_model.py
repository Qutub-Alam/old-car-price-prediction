import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

from catboost import CatBoostRegressor


# =========================================
# PATHS
# =========================================

DATA_PATH = "../dataset/car data 4k.csv"
MODEL_PATH = "../model/car_price_model.cbm"


# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# ==========================================
# REMOVE EXACT DUPLICATES
# ==========================================

df = df.drop_duplicates()

print("After removing duplicates:", df.shape)


# ==========================================
# CREATE CAR AGE
# ==========================================

REFERENCE_YEAR = 2026

df["car_age"] = REFERENCE_YEAR - df["year"]
df["km_driven_log"] = np.log1p(df["km_driven"])


# ==========================================
# EXTRACT BRAND
# ==========================================

def get_brand(name):

    if name.startswith("Land Rover"):
        return "Land Rover"

    return name.split()[0]


df["brand"] = df["name"].apply(get_brand)


# ==========================================
# EXTRACT MODEL FAMILY
# ==========================================

def get_model(name):

    parts = name.split()

    # Land Rover
    if parts[0] == "Land" and len(parts) > 1:

        if len(parts) > 2:
            return "Land Rover " + parts[2]

        return "Land Rover"

    # Mercedes-Benz
    if parts[0] == "Mercedes-Benz":

        if len(parts) >= 3:
            return " ".join(parts[:3])

        return "Mercedes-Benz"

    # Normal brands
    if len(parts) >= 2:
        return " ".join(parts[:2])

    return name


df["model"] = df["name"].apply(get_model)


# ==========================================
# FEATURES
# ==========================================

features = [
    "name",
    "model",
    "year",
    "car_age",
    "km_driven",
    "km_driven_log",
    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

target = "selling_price"

X = df[features].copy()
y = df[target]


# ==========================================
# CATEGORICAL FEATURES
# ==========================================

categorical_features = [
    "name",
    "model",
    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]


# ==========================================
# CONVERT CATEGORICAL COLUMNS TO STRING
# ==========================================

for column in categorical_features:
    X[column] = X[column].astype(str)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# CATBOOST MODEL
# ==========================================

model = CatBoostRegressor(
    iterations=1500,
    learning_rate=0.03,
    depth=8,
    loss_function="MAE",
    random_seed=42,

    # IMPORTANT:
    # Prevent CatBoost from creating catboost_info
    allow_writing_files=False,

    verbose=False
)


# ==========================================
# TRAIN
# ==========================================

print("Training model...")

model.fit(
    X_train,
    y_train,
    cat_features=categorical_features
)

print("Training complete.")


# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# PERFORMANCE
# ==========================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

r2 = r2_score(
    y_test,
    y_pred
)


print()
print("===== MODEL PERFORMANCE =====")
print(f"Mean Absolute Error: ₹{mae:,.2f}")
print(f"R² Score: {r2:.4f}")


# ==========================================
# SAVE MODEL
# ==========================================

os.makedirs(
    os.path.dirname(MODEL_PATH),
    exist_ok=True
)

model.save_model(MODEL_PATH)

print()
print(f"Model saved to: {MODEL_PATH}")