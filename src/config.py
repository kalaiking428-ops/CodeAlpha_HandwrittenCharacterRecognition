"""Configuration and EMNIST Balanced character label mappings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLES_DIR = PROJECT_ROOT / "samples"

IMAGE_SIZE = 28
NUM_CLASSES = 47

# EMNIST Balanced mapping (47 classes: 0-9, A-Z, and 11 distinct lowercase letters)
EMNIST_BALANCED_LABELS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t",
]

EMNIST_OPENML_URL = "https://openml.org/data/v1/download/18660482/EMNIST_Balanced.arff.gz"
LOCAL_OPENML_CACHE = (
    Path.home()
    / "scikit_learn_data"
    / "openml"
    / "openml.org"
    / "data"
    / "v1"
    / "download"
    / "18660482"
    / "EMNIST_Balanced.arff.gz"
)
