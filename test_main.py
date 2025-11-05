import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "churn_api_requests_total" in response.text

def test_predict_valid_input():
    payload = {
        "CreditScore": 0.367013,
        "Geography": 0,
        "Gender": 1,
        "Age": 32,
        "Tenure": 6,
        "Balance": -1.225848,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 1.373784
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "probability" in data
    assert data["prediction"] in [0, 1]

def test_predict_invalid_input():
    payload = {"CreditScore": 0.5}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422