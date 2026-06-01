from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import TEST_SIZE, RANDOM_SEED


def get_column_types(X):
    num_cols = X.select_dtypes(include=["float64", "int64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    return num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ])


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED):
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def prepare_features_target(df, target_col="Churn"):
    X = df.drop(target_col, axis=1)
    y = (df[target_col] == "Yes").astype(int)
    return X, y
