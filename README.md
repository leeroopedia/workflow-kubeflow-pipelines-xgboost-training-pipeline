# XGBoost Training Pipeline for Kubeflow Pipelines

> End-to-end ML pipeline that loads tabular data, trains XGBoost regression models in CSV and Parquet formats, and validates cross-format prediction compatibility using Kubeflow Pipelines.

## Overview

### What is this?

This is a complete machine learning pipeline built on Kubeflow Pipelines (KFP) that trains XGBoost gradient-boosted tree models on the Chicago Taxi dataset. It demonstrates how to wire together reusable KFP components to load data, train models, make predictions, and convert between data formats — all orchestrated as a reproducible DAG.

### Why use this?

Building ML training pipelines from scratch involves significant boilerplate: data loading, format handling, model serialization, and execution orchestration. This pipeline solves that by using KFP's reusable component system — pre-built, versioned components loaded from URLs — so you get a working, production-style pipeline without reimplementing common ML operations. It also validates that models are format-agnostic, a property important for real-world deployments where data may arrive in different formats.

### When to use this?

Use this pipeline when you need to:

- Train an XGBoost regression model on structured tabular data through Kubeflow Pipelines
- Learn how KFP orchestrates multi-step ML workflows with reusable components
- Validate that your ML models work across data serialization formats (CSV and Parquet)

**Example use cases:**

- Training a tip-prediction model on taxi ride data with configurable date ranges and columns
- Prototyping a KFP pipeline that chains data loading, training, and prediction components
- Verifying XGBoost model portability across CSV and Parquet data formats

---

## Quick Start

### Prerequisites

- Python 3.10+
- Access to a running Kubeflow Pipelines deployment (for submission), or use compile-only mode
- `pip` for dependency installation

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-kubeflow-pipelines-xgboost-training-pipeline.git
cd workflow-kubeflow-pipelines-xgboost-training-pipeline
pip install -r requirements.txt
```

### Basic Usage

**Compile the pipeline to YAML** (no KFP cluster needed):

```bash
python scripts/compile_pipeline.py --output pipeline.yaml
```

**Submit the pipeline to a running KFP instance:**

```bash
python scripts/run_pipeline.py --endpoint http://localhost:8080
```

**Submit and wait for completion:**

```bash
python scripts/run_pipeline.py --endpoint http://localhost:8080 --wait --timeout 3600
```

---

## Project Structure

```
workflow-kubeflow-pipelines-xgboost-training-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── pipeline_config.yaml        # Default pipeline parameters
├── src/
│   ├── __init__.py
│   ├── components/
│   │   ├── __init__.py
│   │   └── loaders.py              # Reusable KFP component loaders
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── xgboost_pipeline.py     # Pipeline DAG definition
│   └── utils/
│       ├── __init__.py
│       └── config.py               # YAML config loader
├── scripts/
│   ├── compile_pipeline.py         # Compile pipeline to IR YAML
│   └── run_pipeline.py             # Submit pipeline to KFP
└── tests/
    ├── __init__.py
    ├── test_config.py              # Config loading tests
    └── test_components.py          # Component URL validation tests
```

**Why this structure?** The project follows an ML pipeline convention: `src/components/` isolates reusable component definitions, `src/pipeline/` contains the DAG wiring, `config/` externalizes parameters, and `scripts/` provides clear entry points for compilation and execution. This separation makes it straightforward to swap components, adjust hyperparameters, or extend the pipeline without touching unrelated code.

---

## Configuration

Pipeline parameters are defined in `config/pipeline_config.yaml`. The pipeline itself uses hardcoded defaults matching the reference implementation, but this config file documents all tunable values for reference and can be integrated into custom pipeline variants.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.where` | SQL WHERE clause filtering Chicago Taxi rows | `trip_start_timestamp >= "2019-01-01" AND trip_start_timestamp < "2019-02-01"` |
| `data.select` | Comma-separated columns to include | `tips,trip_seconds,trip_miles,...` |
| `data.limit` | Maximum number of rows to fetch | `10000` |
| `training.label_column_index` | Zero-based index of the target column (for CSV) | `0` |
| `training.label_column_name` | Name of the target column (for Parquet) | `tips` |
| `training.objective` | XGBoost objective function | `reg:squarederror` |
| `training.num_iterations` | Number of boosting rounds | `200` |
| `resources.memory_limit` | Kubernetes memory limit for training tasks | `1Gi` |
| `kfp.endpoint` | KFP API server URL (`null` for in-cluster) | `null` |

---

## Detailed Usage

### Pipeline Steps

The pipeline executes the following DAG:

```
Load Training Data ──┬── Train Model on CSV ──┬── Predict on CSV
                     │                        │
                     │                        └── Cross-Format Validation
                     │                                    ▲
                     └── Convert to Parquet ──┬── Train Model on Parquet ─┘
                                              │
                                              └── Cross-Format Validation
```

1. **Load Training Data** — Fetches rows from the Chicago Taxi dataset with SQL-like filtering. Outputs CSV data.
2. **Train Model on CSV** — Trains an XGBoost regression model (`reg:squarederror`) on the CSV data for 200 boosting rounds. Memory-limited to 1Gi.
3. **Predict on CSV** — Generates predictions using the CSV-trained model on the original CSV data.
4. **Convert to Parquet** — Converts the CSV training data to Apache Parquet format.
5. **Train Model on Parquet** — Trains a second XGBoost model on the Parquet data using column names instead of indices.
6. **Cross-Format Validation** — Runs two cross-format predictions: CSV-trained model on Parquet data, and Parquet-trained model on CSV data. Validates that the underlying model representation is format-agnostic.

### Advanced Options

**Compile-only mode** generates a portable YAML file you can upload to any KFP deployment through the UI:

```bash
python scripts/compile_pipeline.py --output my_pipeline.yaml
```

**Custom KFP endpoint:**

```bash
python scripts/run_pipeline.py --endpoint https://kfp.my-cluster.example.com
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Imports follow the `isort` default grouping (stdlib, third-party, local).

---

## References

- [Kubeflow Pipelines Repository](https://github.com/kubeflow/pipelines) — Source of the reusable XGBoost components
- [KFP SDK Documentation](https://kubeflow-pipelines.readthedocs.io/en/stable/) — Official SDK reference
- [XGBoost Documentation](https://xgboost.readthedocs.io/) — XGBoost library reference
- [Chicago Taxi Dataset](https://data.cityofchicago.org/Transportation/Taxi-Trips/wrvz-psew) — Underlying data source

---

## License

Apache License 2.0
