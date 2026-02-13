#!/usr/bin/env python3
"""
Compile the XGBoost training pipeline to KFP IR YAML.

Produces a portable pipeline YAML file that can be uploaded to any
Kubeflow Pipelines deployment.

Usage:
    python scripts/compile_pipeline.py
    python scripts/compile_pipeline.py --output pipeline.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Ensure project root is on the path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=str,
        default="pipeline_output/xgboost_pipeline.yaml",
        help="Output path for the compiled pipeline YAML (default: pipeline_output/xgboost_pipeline.yaml)",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Compiling XGBoost training pipeline...")

    from kfp import compiler

    from src.pipeline import xgboost_pipeline

    compiler.Compiler().compile(
        pipeline_func=xgboost_pipeline,
        package_path=str(output_path),
    )

    logger.info("Pipeline compiled successfully: %s", output_path)


if __name__ == "__main__":
    main()
