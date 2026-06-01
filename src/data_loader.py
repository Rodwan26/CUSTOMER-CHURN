import pandas as pd
from src.config import RAW_DATA_PATH


def load_data(path=RAW_DATA_PATH):
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns from {path}")
    return df


def get_basic_info(df):
    print("Shape:", df.shape)
    print("\n--- info() ---")
    df.info()
    print("\n--- Missing values ---")
    missing = df.isnull().sum()
    pct = (missing / len(df) * 100).round(2)
    m = pd.DataFrame({"Missing": missing, "%": pct})
    return m[m["Missing"] > 0].sort_values("Missing", ascending=False)
