"""Project-wide constants and paths."""

from pathlib import Path

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.15

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Folder names are the labels. TensorFlow sorts them alphabetically.
CLASS_NAMES = ["Closed", "Open", "no_yawn", "yawn"]

STAGES = ["Alert", "Mild Fatigue", "Severe Fatigue"]

# 4-class -> 3-level fatigue mapping required by the project brief.
STAGE_OF_CLASS = {
    "open": 0,
    "no_yawn": 0,
    "yawn": 1,
    "closed": 2,
}

STAGE_COLORS = ["#2e7d32", "#f9a825", "#c62828"]
