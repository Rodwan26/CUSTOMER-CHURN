import os
from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# --- Data ---
RAW_DATA_PATH = DATA_DIR / "dirty_data.csv"
ORIGINAL_DATA_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_SAVE_PATH = MODELS_DIR / "best_model.joblib"

# --- Random seed ---
RANDOM_SEED = 42

# --- Model parameters ---
TEST_SIZE = 0.2
RF_N_ESTIMATORS = [100, 200]
RF_MAX_DEPTH = [10, 15, None]
RF_CV_FOLDS = 5
RF_SCORING = "recall"

XGB_N_ESTIMATORS = 200
XGB_MAX_DEPTH = 5
XGB_LEARNING_RATE = 0.1
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BY_TREE = 0.8

# --- Threshold tuning ---
THRESHOLDS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
