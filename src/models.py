import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
from src.config import (
    RANDOM_SEED, RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_CV_FOLDS, RF_SCORING,
    XGB_N_ESTIMATORS, XGB_MAX_DEPTH, XGB_LEARNING_RATE,
    XGB_SUBSAMPLE, XGB_COLSAMPLE_BY_TREE, MODEL_SAVE_PATH,
)
from src.utils import print_eval


def train_logistic_regression(pipeline, X_train, y_train, X_test, y_test):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    print_eval(y_test, y_pred, y_proba, "Logistic Regression")
    return pipeline, y_pred, y_proba


def train_random_forest_gridsearch(pipeline, X_train, y_train, X_test, y_test):
    param_grid = {
        "rf__n_estimators": RF_N_ESTIMATORS,
        "rf__max_depth": RF_MAX_DEPTH,
    }
    grid = GridSearchCV(
        pipeline, param_grid, cv=RF_CV_FOLDS, scoring=RF_SCORING, n_jobs=-1
    )
    grid.fit(X_train, y_train)

    print(f"Best params: {grid.best_params_}")
    print(f"Best CV recall: {grid.best_score_:.4f}")

    y_pred = grid.predict(X_test)
    y_proba = grid.predict_proba(X_test)[:, 1]
    print_eval(y_test, y_pred, y_proba, "Random Forest (tuned)")
    return grid, y_pred, y_proba


def train_xgboost(pipeline, X_train, y_train, X_test, y_test):
    scale_pos = (len(y_train) - y_train.sum()) / y_train.sum()
    pipeline.named_steps["xgb"].set_params(scale_pos_weight=scale_pos)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    print_eval(y_test, y_pred, y_proba, "XGBoost")
    return pipeline, y_pred, y_proba


def save_pipeline(pipeline, path=MODEL_SAVE_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"Pipeline saved to {path}")


def load_pipeline(path=MODEL_SAVE_PATH):
    pipeline = joblib.load(path)
    print(f"Pipeline loaded from {path}")
    return pipeline
