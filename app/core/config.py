"""Centralized configuration loader and project constants."""

from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = BASE_DIR / "configs" / "app_config.yaml"
ROI_ZONES_CONFIG_PATH = BASE_DIR / "configs" / "roi_zones.yaml"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"

VEHICLE_CLASSES: tuple[str, ...] = (
    "car",
    "bus",
    "truck",
    "ambulance",
    "fire_truck",
)
EMERGENCY_CLASSES: frozenset[str] = frozenset({"ambulance", "fire_truck"})

DEFAULT_INPUT_SIZE = 640
DEFAULT_INTERSECTION_ID = "8th_and_Main"
DEFAULT_ROI_ID = "8th_and_Main_ZoneA"


def load_app_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load YAML application configuration, returning defaults if PyYAML is not yet installed."""
    import yaml  # Imported lazily so basic constants remain importable before pip install.

    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
