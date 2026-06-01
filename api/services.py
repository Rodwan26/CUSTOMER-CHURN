from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from api.schemas import CustomerData, PredictionResponse
from src.data_cleaning import clean_data


class PredictionService:
    def __init__(self, pipeline_path: Path, version: str = "v1"):
        self._pipeline: Pipeline = joblib.load(pipeline_path)
        self.model_version = version

    def predict(self, customer: CustomerData) -> PredictionResponse:
        df = pd.DataFrame([customer.model_dump()])
        df_clean = clean_data(df)
        proba = self._pipeline.predict_proba(df_clean)[0, 1]
        pred = "Yes" if proba >= 0.5 else "No"
        return PredictionResponse(
            churn_probability=round(float(proba), 4),
            churn_prediction=pred,
            model_version=self.model_version,
        )

    def predict_batch(self, customers: list[CustomerData]) -> list[PredictionResponse]:
        df = pd.DataFrame([c.model_dump() for c in customers])
        df_clean = clean_data(df)
        probas = self._pipeline.predict_proba(df_clean)[:, 1]
        return [
            PredictionResponse(
                churn_probability=round(float(p), 4),
                churn_prediction="Yes" if p >= 0.5 else "No",
                model_version=self.model_version,
            )
            for p in probas
        ]
