from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import joblib
import numpy as np
import logging
import time
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

# ----------------------
# Logging
# ----------------------
logger = logging.getLogger("churn_api")
logger.setLevel(logging.INFO)
fh = logging.FileHandler("app.log")
fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
fh.setFormatter(fmt)
logger.addHandler(fh)

# ----------------------
# Prometheus metrics
# ----------------------
REQUEST_COUNT = Counter("churn_api_requests_total", "Total number of prediction requests")
REQUEST_LATENCY = Histogram("churn_api_request_latency_seconds", "Latency for prediction requests (seconds)")

# ----------------------
# FastAPI app + CORS
# ----------------------
app = FastAPI(title="Churn Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------
# Input model (order matches X_train)
# ----------------------
class ChurnFeatures(BaseModel):
    CreditScore: float = Field(..., example=0.367013)
    Geography: int = Field(..., ge=0, example=0)
    Gender: int = Field(..., ge=0, le=1, example=1)
    Age: int = Field(..., ge=0, example=32)
    Tenure: int = Field(..., ge=0, example=6)
    Balance: float = Field(..., example=-1.225848)
    NumOfProducts: int = Field(..., ge=0, example=2)
    HasCrCard: int = Field(..., ge=0, le=1, example=1)
    IsActiveMember: int = Field(..., ge=0, le=1, example=1)
    EstimatedSalary: float = Field(..., example=1.373784)

# ----------------------
# Load model
# ----------------------
MODEL_PATH = "churn_model.pkl"
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    logger.exception("Failed to load model")
    raise RuntimeError(f"Could not load model from {MODEL_PATH}: {e}")

# ----------------------
# Health and metrics endpoints
# ----------------------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metrics")
def metrics():
    """Expose Prometheus metrics"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

# ----------------------
# Prediction endpoint
# ----------------------
@app.post("/predict")
def predict(features: ChurnFeatures):
    start = time.time()
    REQUEST_COUNT.inc()

    # preserve order exactly as in training
    feature_order = [
        "CreditScore", "Geography", "Gender", "Age", "Tenure",
        "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"
    ]
    try:
        values = [getattr(features, f) for f in feature_order]
    except Exception as e:
        logger.exception("Invalid input")
        raise HTTPException(status_code=400, detail=f"Invalid input: {e}")

    X = np.array([values], dtype=float)

    try:
        prob = model.predict_proba(X)[0, 1] if hasattr(model, "predict_proba") else None
        pred = int(model.predict(X)[0])
    except Exception as e:
        logger.exception("Model prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    latency = time.time() - start
    REQUEST_LATENCY.observe(latency)

    # log input and output
    logger.info(f"input={values} prediction={pred} prob={prob:.6f} latency={latency:.4f}s")

    return {"prediction": pred, "probability": None if prob is None else float(f"{prob:.6f}"), "latency_seconds": float(f"{latency:.4f}")}

# ----------------------
# Run: use uvicorn main:app --reload --host 0.0.0.0 --port 8000
# ----------------------
