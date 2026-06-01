#!/usr/bin/env python
"""
Predict churn for new customer data using the saved model.

Usage:
    python scripts/predict.py --input path/to/new_customers.csv
    python scripts/predict.py --input path/to/new_customers.csv --threshold 0.3
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import pandas as pd
import numpy as np
from src.models import load_pipeline
from src.data_cleaning import clean_data
from src.config import MODEL_SAVE_PATH


def predict(input_path, threshold=0.5, model_path=MODEL_SAVE_PATH):
    # Load
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} records from {input_path}")

    # Clean
    df_clean = clean_data(df.copy())

    # Load pipeline (includes preprocessor + model)
    pipeline = load_pipeline(model_path)

    # Predict
    X = df_clean.drop(columns=["Churn"], errors="ignore")
    y_proba = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    # Results
    results = df.copy()
    results["churn_probability"] = y_proba.round(4)
    results["churn_prediction"] = y_pred
    results["churn_prediction"] = results["churn_prediction"].map({0: "No", 1: "Yes"})

    print(f"\nPredictions (threshold={threshold}):")
    print(f"  Will churn (Yes): {(y_pred == 1).sum()}")
    print(f"  Will stay  (No):  {(y_pred == 0).sum()}")
    print(f"  Avg churn prob:  {y_proba.mean():.2%}")
    print()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict customer churn")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to CSV file with customer data")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold for churn (default: 0.5)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save predictions CSV")
    args = parser.parse_args()

    results = predict(args.input, threshold=args.threshold)

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"Results saved to {args.output}")
    else:
        print("\nFirst 10 predictions:")
        print(results[["churn_probability", "churn_prediction"]].head(10).to_string())
