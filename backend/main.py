
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# -------------------------------------------------
# PATHS AND MODEL LOADING
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "vehicle_model.pkl"
DATA_PATH = BASE_DIR / "dataset" / "Car details v3.csv"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"

if not MODEL_PATH.exists():
    raise RuntimeError("Trained model not found. Train the model first.")

package = joblib.load(MODEL_PATH)

pipeline = package["pipeline"]
features = package["features"]
metrics = package["metrics"]

df = pd.read_csv(DATA_PATH)

# Extract brand from vehicle name
df["brand"] = (
    df["name"]
    .astype(str)
    .str.split()
    .str[0]
    .str.lower()
)

app = FastAPI(
    title="Smart Used Vehicle Intelligence API",
    description="Machine learning-based used vehicle resale price prediction",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------
# INPUT VALIDATION
# -------------------------------------------------

class VehicleInput(BaseModel):
    brand: str = Field(min_length=1)
    year: int = Field(ge=1990, le=2026)
    km_driven: float = Field(ge=0, le=1000000)

    fuel: str
    seller_type: str
    transmission: str
    owner: str

    mileage: float = Field(gt=0, le=100)
    engine: float = Field(gt=0, le=10000)
    max_power: float = Field(gt=0, le=2000)
    seats: float = Field(ge=1, le=20)


# -------------------------------------------------
# PREPARE VEHICLE DATA
# -------------------------------------------------

def prepare_vehicle(data):
    vehicle = data.model_dump()

    vehicle["brand"] = vehicle["brand"].strip().lower()
    vehicle["fuel"] = vehicle["fuel"].strip()
    vehicle["seller_type"] = vehicle["seller_type"].strip()
    vehicle["transmission"] = vehicle["transmission"].strip()
    vehicle["owner"] = vehicle["owner"].strip()

    return pd.DataFrame(
        [[vehicle[col] for col in features]],
        columns=features
    )


# -------------------------------------------------
# EXPLAINABLE AI
# Local reference-profile feature ablation
# -------------------------------------------------


def explain_prediction(vehicle_df, prediction):

    reference = {}

    for col in features:

        if col in [
            "year", "km_driven", "mileage",
            "engine", "max_power", "seats"
        ]:
            reference[col] = float(
                pd.to_numeric(df[col], errors="coerce").median()
            )
        else:
            mode_values = df[col].mode()

            reference[col] = (
                mode_values.iloc[0]
                if not mode_values.empty
                else "Unknown"
            )

    contributions = []

    for col in features:

        changed = vehicle_df.copy()
        changed.loc[0, col] = reference[col]

        reference_prediction = float(
            pipeline.predict(changed)[0]
        )

        impact = float(prediction - reference_prediction)

        contributions.append({
            "feature": col,
            "value": str(vehicle_df.loc[0, col]),
            "impact": round(impact, 2),
            "direction": (
                "increases" if impact > 0
                else "decreases" if impact < 0
                else "neutral"
            )
        })

    contributions.sort(
        key=lambda x: abs(x["impact"]),
        reverse=True
    )

    return contributions


# -------------------------------------------------
# HEALTH CHECK
# -------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Smart Used Vehicle Intelligence API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": package["model_name"]
    }


# -------------------------------------------------
# MODEL PERFORMANCE
# -------------------------------------------------

@app.get("/metrics")
def get_metrics():
    return {
        "model": package["model_name"],
        "metrics": package["metrics"],
        "model_comparison": json_safe_comparison(),
        "training_records": package["training_rows"],
        "testing_records": package["testing_rows"],
        "error_margin_90": package["error_margin_90"]
    }


def json_safe_comparison():
    import json

    with open(METRICS_PATH, "r") as file:
        report = json.load(file)

    return report["model_comparison"]


# -------------------------------------------------
# MARKET DASHBOARD
# -------------------------------------------------

@app.get("/dashboard")
def dashboard():

    data = df.copy()

    data["brand"] = (
        data["name"].fillna("Unknown")
        .astype(str).str.split().str[0]
    )

    data["selling_price"] = pd.to_numeric(
        data["selling_price"], errors="coerce"
    )

    data["year"] = pd.to_numeric(
        data["year"], errors="coerce"
    )

    data["km_driven"] = pd.to_numeric(
        data["km_driven"], errors="coerce"
    )

    clean = data.dropna(subset=["selling_price", "year"])

    brand_data = (
        clean.groupby("brand")["selling_price"]
        .agg(["mean", "count"])
        .query("count >= 10")
        .sort_values("mean", ascending=False)
        .head(10)
        .reset_index()
    )

    fuel_data = (
        clean.groupby("fuel")["selling_price"]
        .mean()
        .reset_index()
    )

    transmission_data = (
        clean.groupby("transmission")["selling_price"]
        .mean()
        .reset_index()
    )

    age_data = (
        clean.assign(age=2026 - clean["year"])
        .groupby("age")["selling_price"]
        .mean()
        .reset_index()
        .sort_values("age")
    )

    mileage_data = (
        clean.dropna(subset=["km_driven"])
        .groupby(
            pd.cut(
                clean["km_driven"],
                bins=[-1, 20000, 50000, 100000, 200000, 1000000],
                labels=[
                    "0–20K", "20–50K", "50–100K",
                    "100–200K", "200K+"
                ]
            )
        )["selling_price"]
        .mean()
        .reset_index()
    )

    return {
        "total_listings": int(len(clean)),
        "average_price": round(float(clean["selling_price"].mean()), 2),
        "median_price": round(float(clean["selling_price"].median()), 2),
        "average_km_driven": round(float(clean["km_driven"].mean()), 2),
        "brand_comparison": [
            {
                "brand": str(row.brand),
                "average_price": round(float(row.mean), 2),
                "count": int(row.count)
            }
            for row in brand_data.itertuples()
        ],
        "fuel_comparison": [
            {
                "fuel": str(row.fuel),
                "average_price": round(float(row.selling_price), 2)
            }
            for row in fuel_data.itertuples()
        ],
        "transmission_comparison": [
            {
                "transmission": str(row.transmission),
                "average_price": round(float(row.selling_price), 2)
            }
            for row in transmission_data.itertuples()
        ],
        "age_trend": [
            {
                "age": int(row.age),
                "average_price": round(float(row.selling_price), 2)
            }
            for row in age_data.itertuples()
        ],
        "driven_distance_comparison": [
            {
                "distance": str(row[0]),
                "average_price": round(float(row[1]), 2)
            }
            for row in mileage_data.itertuples(index=False, name=None)
            if pd.notna(row[0]) and pd.notna(row[1])
        ]
    }


# -------------------------------------------------
# PRICE PREDICTION
# -------------------------------------------------

@app.post("/predict")
def predict(vehicle: VehicleInput):

    try:
        vehicle_df = prepare_vehicle(vehicle)

        prediction = float(
            pipeline.predict(vehicle_df)[0]
        )

        if not np.isfinite(prediction):
            raise ValueError("Model returned an invalid prediction.")

        prediction = max(0, prediction)

        margin = float(package["error_margin_90"])

        lower = max(0, prediction - margin)
        upper = prediction + margin

        explanations = explain_prediction(
            vehicle_df,
            prediction
        )

        return {
            "success": True,
            "predicted_price": round(prediction, 2),
            "price_range": {
                "lower": round(lower, 2),
                "upper": round(upper, 2)
            },
            "currency": "INR",
            "model": package["model_name"],
            "explanation_method": "Local reference-profile feature ablation",
            "explanations": explanations,
            "metrics": metrics
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
