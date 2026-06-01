import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Depends

from api.schemas import CustomerData, PredictionResponse, HealthResponse
from api.services import PredictionService
from api.dependencies import get_prediction_service

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


@app.get("/", tags=["health"])
def root():
    return {"message": "Customer Churn Prediction API", "status": "ready"}


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health(service: PredictionService = Depends(get_prediction_service)):
    return HealthResponse(status="ok", model_version=service.model_version)


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(
    customer: CustomerData,
    service: PredictionService = Depends(get_prediction_service),
):
    return service.predict(customer)


@app.post("/predict/batch", tags=["prediction"])
def predict_batch(
    customers: list[CustomerData],
    service: PredictionService = Depends(get_prediction_service),
):
    return service.predict_batch(customers)
