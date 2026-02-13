#!/usr/bin/env python3
"""
Submit the XGBoost training pipeline to a Kubeflow Pipelines deployment.

Connects to a running KFP instance and creates a new pipeline run.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --endpoint http://localhost:8080
    python scripts/run_pipeline.py --endpoint http://localhost:8080 --wait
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
        "--endpoint",
        type=str,
        default=None,
        help="KFP API server endpoint (default: None for in-cluster)",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the pipeline run to complete",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Timeout in seconds when using --wait (default: 3600)",
    )
    args = parser.parse_args()

    import kfp

    from src.pipeline import xgboost_pipeline

    logger.info("Connecting to KFP at: %s", args.endpoint or "in-cluster")
    client = kfp.Client(host=args.endpoint)

    logger.info("Submitting XGBoost training pipeline...")
    run = client.create_run_from_pipeline_func(
        xgboost_pipeline,
        arguments={},
    )
    logger.info("Pipeline run created: %s", run.run_id)

    if args.wait:
        logger.info("Waiting for run to complete (timeout: %ds)...", args.timeout)
        result = run.wait_for_run_completion(timeout=args.timeout)
        logger.info("Run completed with status: %s", result.run.status)


if __name__ == "__main__":
    main()
