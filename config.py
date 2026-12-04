"""Project configuration. Adjust paths and clustering settings here."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"

# The full AWS dataset is approximately 3.1 GB. Set MAX_ROUTES to an integer
# (e.g. 500) for a quick first run, or None to process all available routes.
MAX_ROUTES = 1000
RANDOM_STATE = 42
K_MIN = 2
K_MAX = 10
N_INIT = 20
