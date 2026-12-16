"""Central configuration and path management for TrafficFlow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"


@dataclass(frozen=True)
class CityConfig:
    """Spatial bounding box and modeling thresholds for the MetroFlow urban network."""

    city_name: str = "MetroFlow Downtown & Midtown Grid"
    center_lat: float = 40.7484
    center_lon: float = -73.9857
    min_lat: float = 40.7000
    max_lat: float = 40.7950
    min_lon: float = -74.0250
    max_lon: float = -73.9350
    min_valid_speed_kmh: float = 2.0
    max_valid_speed_kmh: float = 120.0
    congestion_ratio_threshold: float = 0.55  # speed / speed_limit < 0.55 => congested
    severe_ratio_threshold: float = 0.35
    random_seed: int = 42


CITY_CONFIG = CityConfig()


def ensure_directories() -> None:
    """Create standard data and artifact directories if missing."""
    for path in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
