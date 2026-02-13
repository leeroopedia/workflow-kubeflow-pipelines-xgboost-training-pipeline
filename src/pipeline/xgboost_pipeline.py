"""
XGBoost Training Pipeline definition.

Defines the end-to-end Kubeflow Pipeline that:
1. Loads training data from the Chicago Taxi dataset
2. Trains an XGBoost model on CSV data
3. Generates predictions on CSV data
4. Converts data to Apache Parquet format
5. Trains an XGBoost model on Parquet data
6. Validates cross-format prediction compatibility

Usage:
    from src.pipeline import xgboost_pipeline
    # Compile or submit the pipeline
"""

import kfp
from kfp import components

from src.components.loaders import _COMPONENT_URLS

# Load all reusable components at module level
chicago_taxi_dataset_op = components.load_component_from_url(
    _COMPONENT_URLS["chicago_taxi_dataset"]
)
convert_csv_to_apache_parquet_op = components.load_component_from_url(
    _COMPONENT_URLS["csv_to_parquet"]
)
xgboost_train_on_csv_op = components.load_component_from_url(
    _COMPONENT_URLS["xgboost_train_csv"]
)
xgboost_predict_on_csv_op = components.load_component_from_url(
    _COMPONENT_URLS["xgboost_predict_csv"]
)
xgboost_train_on_parquet_op = components.load_component_from_url(
    _COMPONENT_URLS["xgboost_train_parquet"]
)
xgboost_predict_on_parquet_op = components.load_component_from_url(
    _COMPONENT_URLS["xgboost_predict_parquet"]
)


@kfp.dsl.pipeline(name="xgboost-training-pipeline")
def xgboost_pipeline() -> None:
    """End-to-end XGBoost training and prediction pipeline.

    This pipeline orchestrates the following steps:
    - Loads the Chicago Taxi dataset as CSV
    - Trains an XGBoost regression model on CSV data
    - Runs predictions with the CSV-trained model
    - Converts training data to Parquet format
    - Trains a second XGBoost model on Parquet data
    - Runs cross-format prediction validation
    """

    # Step 1: Load training data from the Chicago Taxi dataset
    training_data_csv = chicago_taxi_dataset_op(
        where='trip_start_timestamp >= "2019-01-01" AND trip_start_timestamp < "2019-02-01"',
        select="tips,trip_seconds,trip_miles,pickup_community_area,dropoff_community_area,fare,tolls,extras,trip_total",
        limit=10000,
    ).output

    # Step 2: Train XGBoost model on CSV data
    model_trained_on_csv = (
        xgboost_train_on_csv_op(
            training_data=training_data_csv,
            label_column=0,
            objective="reg:squarederror",
            num_iterations=200,
        )
        .set_memory_limit("1Gi")
        .outputs["model"]
    )

    # Step 3: Predict on CSV data using CSV-trained model
    xgboost_predict_on_csv_op(
        data=training_data_csv,
        model=model_trained_on_csv,
        label_column=0,
    ).set_memory_limit("1Gi")

    # Step 4: Convert CSV data to Apache Parquet format
    training_data_parquet = convert_csv_to_apache_parquet_op(
        data=training_data_csv
    ).output

    # Step 5: Train XGBoost model on Parquet data
    model_trained_on_parquet = (
        xgboost_train_on_parquet_op(
            training_data=training_data_parquet,
            label_column_name="tips",
            objective="reg:squarederror",
            num_iterations=200,
        )
        .set_memory_limit("1Gi")
        .outputs["model"]
    )

    # Predict on Parquet data using Parquet-trained model
    xgboost_predict_on_parquet_op(
        data=training_data_parquet,
        model=model_trained_on_parquet,
        label_column_name="tips",
    ).set_memory_limit("1Gi")

    # Step 6: Cross-format prediction validation
    # CSV-trained model predicting on Parquet data
    xgboost_predict_on_parquet_op(
        data=training_data_parquet,
        model=model_trained_on_csv,
        label_column_name="tips",
    ).set_memory_limit("1Gi")

    # Parquet-trained model predicting on CSV data
    xgboost_predict_on_csv_op(
        data=training_data_csv,
        model=model_trained_on_parquet,
        label_column=0,
    ).set_memory_limit("1Gi")
