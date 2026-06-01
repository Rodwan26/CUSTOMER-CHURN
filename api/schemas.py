from pydantic import BaseModel, Field


class CustomerData(BaseModel):
    gender: str = Field(..., example="Male")
    SeniorCitizen: int = Field(..., ge=0, le=1, example=0)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: float = Field(..., ge=0, example=12)
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No")
    InternetService: str = Field(..., example="Fiber optic")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="No")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., ge=0, example=70.0)
    TotalCharges: float = Field(..., ge=0, example=850.0)


class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., ge=0, le=1, example=0.32, description="Probability of churn (0–1)")
    churn_prediction: str = Field(..., example="No", description="'Yes' if churn_probability >= threshold, else 'No'")
    model_version: str = Field(..., example="v1", description="Model version identifier")


class HealthResponse(BaseModel):
    status: str = Field(..., example="ok")
    model_version: str = Field(..., example="v1")
