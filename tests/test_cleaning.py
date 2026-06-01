import sys
sys.path.insert(0, "..")

import pandas as pd
import numpy as np
from src.data_cleaning import (
    clean_total_charges,
    fix_negative_tenure,
    fill_missing_values,
    fix_dtypes,
    drop_customer_id,
    clean_data,
)


def _make_dirty_df():
    data = {
        "customerID": ["A1", "B2", "C3"],
        "gender": ["Male", "Female", None],
        "SeniorCitizen": [0.0, 1.0, None],
        "Partner": ["No", "Yes", "No"],
        "Dependents": ["No", None, "Yes"],
        "tenure": [-5.0, 10.0, None],
        "PhoneService": ["Yes", "No", "Yes"],
        "InternetService": ["DSL", None, "Fiber optic"],
        "MonthlyCharges": [50.0, 70.0, None],
        "TotalCharges": ["100.5", "", "300.0"],
        "Churn": ["No", "Yes", "No"],
    }
    return pd.DataFrame(data)


class TestCleanTotalCharges:
    def test_converts_to_numeric(self):
        df = _make_dirty_df()
        result = clean_total_charges(df)
        assert result["TotalCharges"].dtype == np.float64
        assert result["TotalCharges"].iloc[0] == 100.5

    def test_blank_becomes_nan(self):
        df = _make_dirty_df()
        result = clean_total_charges(df)
        assert pd.isna(result["TotalCharges"].iloc[1])


class TestFixNegativeTenure:
    def test_negatives_replaced_with_median(self):
        df = _make_dirty_df()
        result = fix_negative_tenure(df)
        non_null = result["tenure"].dropna()
        assert (non_null >= 0).all()
        assert non_null.min() > -1

    def test_no_negative_remaining(self):
        df = _make_dirty_df()
        result = fix_negative_tenure(df)
        assert (result["tenure"] < 0).sum() == 0


class TestFillMissingValues:
    def test_no_nans_after_fill(self):
        df = _make_dirty_df()
        df = clean_total_charges(df)
        result = fill_missing_values(df)
        assert result.isnull().sum().sum() == 0


class TestFixDtypes:
    def test_senior_citizen_is_int(self):
        df = _make_dirty_df()
        df["SeniorCitizen"] = df["SeniorCitizen"].fillna(0)
        result = fix_dtypes(df)
        assert result["SeniorCitizen"].dtype == np.int64 or result["SeniorCitizen"].dtype == int


class TestDropCustomerId:
    def test_customer_id_dropped(self):
        df = _make_dirty_df()
        result = drop_customer_id(df)
        assert "customerID" not in result.columns

    def test_no_error_if_missing(self):
        df = pd.DataFrame({"a": [1]})
        result = drop_customer_id(df)
        assert "a" in result.columns


class TestCleanData:
    def test_full_pipeline(self):
        df = _make_dirty_df()
        result = clean_data(df)
        assert "customerID" not in result.columns
        assert result.isnull().sum().sum() == 0
        assert result["SeniorCitizen"].dtype == np.int64 or result["SeniorCitizen"].dtype == int
