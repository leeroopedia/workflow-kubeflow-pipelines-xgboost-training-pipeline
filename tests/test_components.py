"""Tests for component URL definitions."""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.components.loaders import _COMPONENT_URLS


def test_all_component_urls_defined():
    """All expected component keys are present."""
    expected_keys = {
        "chicago_taxi_dataset",
        "csv_to_parquet",
        "xgboost_train_csv",
        "xgboost_predict_csv",
        "xgboost_train_parquet",
        "xgboost_predict_parquet",
    }
    assert set(_COMPONENT_URLS.keys()) == expected_keys


def test_component_urls_are_valid_strings():
    """All component URLs are non-empty strings pointing to GitHub."""
    for key, url in _COMPONENT_URLS.items():
        assert isinstance(url, str), f"{key} URL is not a string"
        assert url.startswith("https://"), f"{key} URL does not start with https://"
        assert "component.yaml" in url, f"{key} URL does not reference a component.yaml"
