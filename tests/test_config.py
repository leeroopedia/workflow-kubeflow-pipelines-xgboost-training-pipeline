"""Tests for configuration loading."""

import sys
from pathlib import Path

import pytest

# Ensure project root is on the path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import load_config


def test_load_default_config():
    """Default config file loads and contains expected keys."""
    config = load_config()
    assert "data" in config
    assert "training" in config
    assert "resources" in config
    assert "kfp" in config


def test_load_config_data_section():
    """Data section has required parameters."""
    config = load_config()
    data = config["data"]
    assert "where" in data
    assert "select" in data
    assert "limit" in data
    assert isinstance(data["limit"], int)


def test_load_config_training_section():
    """Training section has required hyperparameters."""
    config = load_config()
    training = config["training"]
    assert training["label_column_index"] == 0
    assert training["label_column_name"] == "tips"
    assert training["objective"] == "reg:squarederror"
    assert training["num_iterations"] == 200


def test_load_config_missing_file():
    """Loading a non-existent config raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yaml")
