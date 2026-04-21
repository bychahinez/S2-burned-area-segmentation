#config.py
import os
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATASET_DIR = DATASET_DIR = "/home/newusername/Documents/S2_only/Deep Learning and Remote Sensing Dataset For Turkeys Wildfire 2021 Multispectral Sentinel-2 Satellite Imagery/Dataset"

TRAIN_IMAGES_DIR = os.path.join(DATASET_DIR, "Train Images")
TRAIN_MASKS_DIR  = os.path.join(DATASET_DIR, "Train Masks")

OUTPUT_DIR      = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "best_model.pth")
LAST_CHECKPOINT = os.path.join(OUTPUT_DIR, "last_model.pth")
HISTORY_PATH    = os.path.join(OUTPUT_DIR, "training_history.json")
METRICS_PATH    = os.path.join(OUTPUT_DIR, "metrics_summary.json")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

IMAGE_SIZE   = 128
NUM_CHANNELS = 3

TRAIN_SPLIT = 0.8
VAL_SPLIT   = 0.1
TEST_SPLIT  = 0.1

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

UNET_FEATURES = [64, 128, 256, 512]

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_EPOCHS    = 100
BATCH_SIZE    = 128
LEARNING_RATE = 3e-4
WEIGHT_DECAY  = 1e-5

ALPHA_BCE = 0.5
BETA_DICE = 0.5

LR_PATIENCE = 7
LR_FACTOR   = 0.5
LR_MIN      = 1e-7

EARLY_STOP_PATIENCE = 15

NUM_WORKERS = 8
PIN_MEMORY  = True if DEVICE == "cuda" else False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

THRESHOLD = 0.5

PRIMARY_METRIC = "dice"

METRICS = ["dice", "iou", "precision", "recall"]