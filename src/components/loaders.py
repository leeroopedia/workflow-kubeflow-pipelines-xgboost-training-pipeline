"""
Component loaders for the XGBoost training pipeline.

Each function loads a reusable KFP component from its versioned URL.
The URLs point to specific commits in the Kubeflow Pipelines repository,
ensuring reproducible pipeline definitions.
"""

from kfp import components

# Versioned component URLs from the Kubeflow Pipelines repository
_COMPONENT_URLS = {
    "chicago_taxi_dataset": (
        "https://raw.githubusercontent.com/kubeflow/pipelines/"
        "e3337b8bdcd63636934954e592d4b32c95b49129/"
        "components/datasets/Chicago%20Taxi/component.yaml"
    ),
    "csv_to_parquet": (
        "https://raw.githubusercontent.com/kubeflow/pipelines/"
        "0d7d6f41c92bdc05c2825232afe2b47e5cb6c4b3/"
        "components/_converters/ApacheParquet/from_CSV/component.yaml"
    ),
    "xgboost_train_csv": (
        "https://raw.githubusercontent.com/kubeflow/pipelines/"
        "567c04c51ff00a1ee525b3458425b17adbe3df61/"
        "components/XGBoost/Train/component.yaml"
    ),
    "xgboost_predict_csv": (
        "https://raw.githubusercontent.com/kubeflow/pipelines/"
        "31939086d66d633732f75300ce69eb60e9fb0269/"
        "components/XGBoost/Predict/component.yaml"
    ),
    "xgboost_train_parquet": (
        "https://raw.githubusercontent.com/kubeflow/pipelines/"
        "0ae2f30ff24beeef1c64cc7c434f1f652c065192/"
        "components/XGBoost/Train/from_ApacheParquet/component.yaml"
    ),
    "xgboost_predict_parquet": (
        "https://raw.githubusercontent.com/kubeflow/pipelines/"
        "31939086d66d633732f75300ce69eb60e9fb0269/"
        "components/XGBoost/Predict/from_ApacheParquet/component.yaml"
    ),
}


def load_chicago_taxi_dataset_op() -> components.ComponentStore:
    """Load the Chicago Taxi dataset component.

    Returns:
        A KFP component that fetches rows from the Chicago Taxi dataset
        with configurable SQL-like filtering.
    """
    return components.load_component_from_url(_COMPONENT_URLS["chicago_taxi_dataset"])


def load_convert_csv_to_parquet_op() -> components.ComponentStore:
    """Load the CSV-to-Parquet conversion component.

    Returns:
        A KFP component that converts CSV data to Apache Parquet format.
    """
    return components.load_component_from_url(_COMPONENT_URLS["csv_to_parquet"])


def load_xgboost_train_on_csv_op() -> components.ComponentStore:
    """Load the XGBoost CSV training component.

    Returns:
        A KFP component that trains an XGBoost model on CSV-formatted data.
    """
    return components.load_component_from_url(_COMPONENT_URLS["xgboost_train_csv"])


def load_xgboost_predict_on_csv_op() -> components.ComponentStore:
    """Load the XGBoost CSV prediction component.

    Returns:
        A KFP component that runs predictions using an XGBoost model on CSV data.
    """
    return components.load_component_from_url(_COMPONENT_URLS["xgboost_predict_csv"])


def load_xgboost_train_on_parquet_op() -> components.ComponentStore:
    """Load the XGBoost Parquet training component.

    Returns:
        A KFP component that trains an XGBoost model on Parquet-formatted data.
    """
    return components.load_component_from_url(_COMPONENT_URLS["xgboost_train_parquet"])


def load_xgboost_predict_on_parquet_op() -> components.ComponentStore:
    """Load the XGBoost Parquet prediction component.

    Returns:
        A KFP component that runs predictions using an XGBoost model on Parquet data.
    """
    return components.load_component_from_url(_COMPONENT_URLS["xgboost_predict_parquet"])
