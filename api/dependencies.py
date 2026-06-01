from functools import lru_cache
from pathlib import Path

from api.services import PredictionService
from src.config import MODEL_SAVE_PATH


@lru_cache()
def get_prediction_service() -> PredictionService:
    path = Path(str(MODEL_SAVE_PATH))
    return PredictionService(pipeline_path=path, version="v1")
