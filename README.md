# Burned Area Detection – Sentinel-2 U-Net

Baseline binary semantic segmentation pipeline for burned area detection from Sentinel-2 multispectral GeoTIFF patches, implemented in PyTorch using a U-Net architecture.

# Project structure
burned_area_detection/
├── config.py          # Hyperparameters and paths
├── dataset.py         # GeoTIFF dataset and DataLoader
├── model.py           # U-Net model
├── losses.py          # Loss functions and segmentation metrics
├── trainer.py         # Training and validation loops
├── inference.py       # Inference utilities (for new data)
├── train.py           # Training entry point (CLI)
├── burned_area_unet.ipynb  # Notebook version of the pipeline
├── requirements.txt
└── outputs/           # Generated during training/evaluation
    ├── best_model.pth
    ├── last_model.pth
    ├── training_history.json
    └── metrics_summary.json
# Objective

Train a model that takes a Sentinel-2 image patch as input and predicts a binary mask:

1 → burned area
0 → non-burned area
Dataset format
# DATASET_DIR/
├── Train Images/   # GeoTIFF image patches
└── Train Masks/    # GeoTIFF binary masks (same filenames or file stems)
Each image must have a corresponding mask
Images and masks are matched by filename or file stem
Non-matching files should be excluded during dataset loading

# Quick start
1. Install dependencies
pip install -r requirements.txt

For GPU support, install the appropriate PyTorch version from the official website:
https://pytorch.org/get-started/locally/

2. Set dataset path

In config.py:

DATASET_DIR = r""

# Outputs
outputs/
├── best_model.pth
├── last_model.pth
├── training_history.json
└── metrics_summary.json

# Description
best_model.pth
Model checkpoint with the highest validation Dice score
last_model.pth
Model from the final training epoch
training_history.json
Per-epoch logs:
training loss
validation loss
Dice
IoU
metrics_summary.json
Final evaluation metrics on the validation/test set:
Dice
IoU
Precision
Recall
Metrics

The model is evaluated using segmentation-specific metrics:

Dice (main metric)
Measures overlap between prediction and ground truth
IoU (Intersection over Union)
Stricter overlap measure
Precision
Measures false alarms
Recall
Measures missed burned areas

⚠️ Accuracy is not used as a primary metric due to class imbalance.

Training setup (baseline)
Component	Choice
Architecture	U-Net
Loss	BCE + Dice
Input scaling	uint16 scaled to [0, 1]
Augmentation	Random horizontal/vertical flips
Optimizer	Adam
Scheduler	ReduceLROnPlateau
Early stopping	Enabled
Inference

After training, use:

best_model.pth

to run predictions on new unseen data via inference.py.

Notes
This project is a baseline pipeline and can be improved through:
better augmentations
improved normalization
class imbalance handling
architecture improvements