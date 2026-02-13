"""
Configuration loading utilities.

Reads pipeline configuration from YAML files and provides typed access
to parameters used throughout the pipeline.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file. Defaults to
            config/pipeline_config.yaml relative to the project root.

    Returns:
        Dictionary containing the parsed configuration.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    if config_path is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        config_path = str(project_root / "config" / "pipeline_config.yaml")

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        return yaml.safe_load(f)
