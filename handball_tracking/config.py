"""Configuration loading and project-local runtime directories."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def configure_runtime() -> None:
    """Keep third-party settings and plotting caches inside the project."""
    for variable, subdir in (("YOLO_CONFIG_DIR", "ultralytics"),
                             ("MPLCONFIGDIR", "matplotlib")):
        directory = ROOT / ".cache" / subdir
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(variable, str(directory))
    os.environ.setdefault("MPLBACKEND", "Agg")


def resolve_path(value: str | Path) -> Path:
    """Resolve configured relative paths against the project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    """Load the complete YAML configuration and validate essential ranges."""
    with resolve_path(path).open() as stream:
        config = yaml.safe_load(stream)
    for name in ("people", "ball", "court"):
        model = config["models"][name]
        if not 0 <= model["confidence"] <= 1 or model["image_size"] < 32:
            raise ValueError(f"Invalid model settings for {name}")
    if config["runtime"]["batch_size"] < 1:
        raise ValueError("batch_size must be positive")
    return config
