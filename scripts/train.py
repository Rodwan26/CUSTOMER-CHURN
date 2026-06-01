#!/usr/bin/env python
"""
Full training pipeline:
  load → clean → split → preprocess → train → evaluate → save
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import pandas as pd

from src.config import RANDOM_SEED
from src.utils import set_seed
from src.data_loader import load_data
from src.data_cleaning import clean_data
from src.features import get_column_types, build_preprocessor, prepare_features_target, split_data
from src.models import (
    train_logistic_regression,
    train_random_forest_gridsearch,
    train_xgboost,
    save_pipeline,
)
from src.visualize import (
    plot_missing_heatmap,
    plot_missing_bar,
    plot_numeric_histograms,
    plot_boxplots_vs_churn,
    plot_categorical_countplots,
    plot_churn_summary,
    plot_roc_curve,
    plot_feature_importances,
)
from src.utils import print_eval

import warnings
warnings.filterwarnings("ignore")


def main():
    set_seed(RANDOM_SEED)

    # 1. Load
    print("=" * 60)
    print("STEP 1: Loading data")
    print("=" * 60)
    df = load_data()

    # 2. EDA
    print("\n" + "=" * 60)
    print("STEP 2: Exploratory Data Analysis")
    print("=" * 60)
    plot_missing_heatmap(df)
    plot_missing_bar(df)
    plot_numeric_histograms(df)
    plot_boxplots_vs_churn(df)
    plot_categorical_countplots(df)
    plot_churn_summary(df)
    print("EDA plots saved to reports/figures/")

    # 3. Clean
    print("\n" + "=" * 60)
    print("STEP 3: Data Cleaning")
    print("=" * 60)
    df = clean_data(df)
    print(f"Shape after cleaning: {df.shape}")
    print(f"NaN remaining: {df.isnull().sum().sum()}")

    # 4. Prepare
    print("\n" + "=" * 60)
    print("STEP 4: Feature Preparation")
    print("=" * 60)
    X, y = prepare_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    num_cols, cat_cols = get_column_types(X)
    preprocessor = build_preprocessor(num_cols, cat_cols)
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"Numeric: {num_cols}")
    print(f"Categorical: {cat_cols}")

    # 5. Train models
    print("\n" + "=" * 60)
    print("STEP 5: Training Models")
    print("=" * 60)

    # 5a. Logistic Regression
    print("\n--- Logistic Regression ---")
    pipe_lr = Pipeline([("pre", preprocessor),
                        ("lr", LogisticRegression(class_weight="balanced",
                                                   random_state=RANDOM_SEED,
                                                   max_iter=1000))])
    _, y_pred_lr, y_prob_lr = train_logistic_regression(pipe_lr, X_train, y_train, X_test, y_test)

    # 5b. Random Forest + GridSearch
    print("\n--- Random Forest + GridSearch ---")
    pipe_rf = Pipeline([("pre", preprocessor),
                        ("rf", RandomForestClassifier(class_weight="balanced",
                                                       random_state=RANDOM_SEED))])
    grid_rf, y_pred_rf, y_prob_rf = train_random_forest_gridsearch(
        pipe_rf, X_train, y_train, X_test, y_test
    )

    # 5c. XGBoost
    print("\n--- XGBoost ---")
    pipe_xgb = Pipeline([("pre", preprocessor),
                         ("xgb", XGBClassifier(
                             n_estimators=200, max_depth=5, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8,
                             random_state=RANDOM_SEED, n_jobs=-1
                         ))])
    _, y_pred_xgb, y_prob_xgb = train_xgboost(pipe_xgb, X_train, y_train, X_test, y_test)

    # 6. ROC Curve
    print("\n" + "=" * 60)
    print("STEP 6: ROC Curve Comparison")
    print("=" * 60)
    probas = {
        "Logistic Regression": y_prob_lr,
        "Random Forest": y_prob_rf,
        "XGBoost": y_prob_xgb,
    }
    plot_roc_curve(y_test, probas)

    # 7. Feature Importances
    print("\n--- Feature Importances ---")
    best_rf = grid_rf.best_estimator_.named_steps["rf"]
    pre_fitted = grid_rf.best_estimator_.named_steps["pre"]
    try:
        feat_names = pre_fitted.get_feature_names_out()
    except Exception:
        feat_names = [f"feat_{i}" for i in range(len(best_rf.feature_importances_))]
    importances = pd.Series(best_rf.feature_importances_, index=feat_names)
    plot_feature_importances(importances, top_n=15)
    print("Top 10 features:")
    print(importances.sort_values(ascending=False).head(10).to_string())

    # 8. Save best model
    print("\n" + "=" * 60)
    print("STEP 8: Saving Model")
    print("=" * 60)
    save_pipeline(grid_rf.best_estimator_)
    print("\nDone! Training complete.")


if __name__ == "__main__":
    main()
