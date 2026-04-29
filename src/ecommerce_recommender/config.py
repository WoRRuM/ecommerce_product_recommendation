"""Project-wide constants.

The project is intentionally lightweight: all CPU-heavy code is limited to two
threads so that the training pipeline can run on a small Yandex Cloud VM.
"""

from pathlib import Path

RANDOM_STATE = 42
N_JOBS = 2

EVENT_WEIGHTS = {
    "view": 1.0,
    "addtocart": 5.0,
    "transaction": 10.0,
}

POSITIVE_EVENTS = ("addtocart", "transaction")

DEFAULT_TOP_K = 10

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
