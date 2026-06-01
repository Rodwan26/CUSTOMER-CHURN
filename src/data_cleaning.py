import pandas as pd
import numpy as np


def clean_total_charges(df):
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def fix_negative_tenure(df):
    neg_mask = df["tenure"] < 0
    df.loc[neg_mask, "tenure"] = df["tenure"].median()
    return df


def fill_missing_values(df):
    num_cols = df.select_dtypes(include=["float64"]).columns
    cat_cols = df.select_dtypes(include=["object", "string"]).columns

    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])
    return df


def fix_dtypes(df):
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    return df


def drop_customer_id(df):
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)
    return df


def clean_data(df):
    df = clean_total_charges(df)
    df = fix_negative_tenure(df)
    df = fill_missing_values(df)
    df = fix_dtypes(df)
    df = drop_customer_id(df)
    return df
