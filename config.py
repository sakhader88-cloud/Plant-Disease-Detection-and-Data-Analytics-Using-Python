"""Shared settings. Change DATA_DIR to wherever PlantVillage is extracted.

Expected layout (one folder per class):
    data/PlantVillage/Apple___Apple_scab/*.jpg
    data/PlantVillage/Apple___healthy/*.jpg
    ...
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "PlantVillage"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

EPOCHS_HEAD = 5       # train only the new classifier head
EPOCHS_FINE = 8       # then fine-tune top of the backbone
LR_HEAD = 1e-3
LR_FINE = 1e-5
FINE_TUNE_LAYERS = 40  # number of backbone layers to unfreeze

KERAS_MODEL_PATH = MODELS_DIR / "plant_model.keras"
TFLITE_PATH = MODELS_DIR / "plant_model.tflite"
LABELS_PATH = MODELS_DIR / "labels.json"
