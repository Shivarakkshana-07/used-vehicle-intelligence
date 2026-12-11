
import re
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -------------------------------------------------
# 1. PROJECT PATHS
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "dataset" / "Car details v3.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )


# -------------------------------------------------
# 2. LOAD DATASET
# -------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", df.shape)
print("\nDataset columns:", df.columns.tolist())

required = [
    "name", "year", "selling_price", "km_driven",
    "fuel", "seller_type", "transmission", "owner"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")


# -------------------------------------------------
# 3. DATA CLEANING
# -------------------------------------------------

def extract_number(value):
    """Extract the first numeric value from a field."""
    if pd.isna(value):
        return np.nan

    match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))

    return float(match.group()) if match else np.nan


df = df.drop_duplicates().copy()

numeric_columns = [
    "year",
    "selling_price",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "seats"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = df[col].apply(extract_number)

# Remove records with invalid target values.
df = df.dropna(subset=["selling_price", "year", "km_driven"])

df = df[
    (df["selling_price"] > 0) &
    (df["selling_price"] <= 10_000_000) &
    (df["year"].between(1990, 2026)) &
    (df["km_driven"].between(0, 1_000_000))
].copy()

# Extract vehicle brand from vehicle name.
df["brand"] = (
    df["name"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
    .str.split()
    .str[0]
    .str.lower()
)

# Remove original name to avoid high-cardinality model names.
features = [
    "brand",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "seats"
]

for col in features:
    if col not in df.columns:
        df[col] = np.nan

X = df[features].copy()
y = df["selling_price"].copy()

categorical_features = [
    "brand", "fuel", "seller_type",
    "transmission", "owner"
]

numerical_features = [
    "year", "km_driven", "mileage",
    "engine", "max_power", "seats"
]

print("\nCleaned dataset shape:", df.shape)


# -------------------------------------------------
# 4. PREPROCESSING
# -------------------------------------------------

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numerical_features),
    ("categorical", categorical_transformer, categorical_features)
])


# -------------------------------------------------
# 5. TRAIN AND COMPARE MODELS
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=2,
        max_features=0.9,
        n_jobs=-1,
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=150,
        min_samples_leaf=2,
        max_features=0.9,
        n_jobs=-1,
        random_state=42
    )
}

results = {}
best_pipeline = None
best_name = None
best_mae = float("inf")

for name, estimator in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])

    print(f"\nTraining {name}...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "R2": round(float(r2), 4)
    }

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2:", round(r2, 4))

    if mae < best_mae:
        best_mae = mae
        best_pipeline = pipeline
        best_name = name


# -------------------------------------------------
# 6. PREDICTION INTERVAL
# -------------------------------------------------

best_predictions = best_pipeline.predict(X_test)

absolute_errors = np.abs(
    y_test.to_numpy() - best_predictions
)

# Empirical 90th percentile of held-out absolute errors.
error_margin = float(
    np.quantile(absolute_errors, 0.90)
)


# -------------------------------------------------
# 7. SAVE TRAINED MODEL
# -------------------------------------------------

model_package = {
    "pipeline": best_pipeline,
    "features": features,
    "model_name": best_name,
    "error_margin_90": error_margin,
    "metrics": results[best_name],
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "dataset_rows": int(len(df)),
    "price_min": float(y.min()),
    "price_max": float(y.max())
}

model_path = MODEL_DIR / "vehicle_model.pkl"

joblib.dump(model_package, model_path)


# -------------------------------------------------
# 8. SAVE EVALUATION REPORT
# -------------------------------------------------

report = {
    "selected_model": best_name,
    "model_comparison": results,
    "error_margin_90": round(error_margin, 2),
    "dataset_rows": len(df),
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
    "target": "selling_price (INR)"
}

with open(MODEL_DIR / "model_metrics.json", "w") as file:
    json.dump(report, file, indent=4)


# -------------------------------------------------
# 9. FINAL OUTPUT
# -------------------------------------------------

print("\n" + "=" * 45)
print("MODEL TRAINING COMPLETED")
print("=" * 45)

print("Selected model:", best_name)
print("Dataset records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("MAE:", round(best_mae, 2))
print("90% error margin:", round(error_margin, 2))
print("Saved model:", model_path)

print("\nModel comparison:")
print(json.dumps(results, indent=4))

print("\nModel is ready for API integration.")
