"""Reusable KFP component loaders for the XGBoost training pipeline."""

from src.components.loaders import (
    load_chicago_taxi_dataset_op,
    load_convert_csv_to_parquet_op,
    load_xgboost_predict_on_csv_op,
    load_xgboost_predict_on_parquet_op,
    load_xgboost_train_on_csv_op,
    load_xgboost_train_on_parquet_op,
)

__all__ = [
    "load_chicago_taxi_dataset_op",
    "load_convert_csv_to_parquet_op",
    "load_xgboost_train_on_csv_op",
    "load_xgboost_predict_on_csv_op",
    "load_xgboost_train_on_parquet_op",
    "load_xgboost_predict_on_parquet_op",
]
