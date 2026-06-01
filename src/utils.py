import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve


def set_seed(seed: int = 42):
    np.random.seed(seed)


def classification_report_df(y_true, y_pred, digits=4):
    """Return classification_report as a DataFrame."""
    report = classification_report(y_true, y_pred, output_dict=True, digits=digits)
    return pd.DataFrame(report).transpose()


def print_eval(y_true, y_pred, y_proba, model_name="Model"):
    print(f"=== {model_name} ===")
    print(classification_report(y_true, y_pred, digits=4))
    print(f"ROC-AUC: {roc_auc_score(y_true, y_proba):.4f}")
    print()
