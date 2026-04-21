"""
inference.py
------------
Minimal inference utilities for burned area detection.
"""

import numpy as np
import torch
import rasterio

import config
from model import UNet


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------

def load_model(
    checkpoint_path=config.CHECKPOINT_PATH,
    device_str=config.DEVICE,
):
    device = torch.device(device_str)

    model = UNet().to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    model.eval()

    print(f"Loaded model from {checkpoint_path}")
    return model


# ---------------------------------------------------------------------------
# Predict single image
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_single(
    image_path,
    model,
    device_str=config.DEVICE,
    threshold=config.THRESHOLD,
):
    device = torch.device(device_str)

    # ---- Load image ----
    with rasterio.open(image_path) as src:
        image = src.read().astype(np.float32)

    image = np.clip(image / 65535.0, 0.0, 1.0)

    tensor = torch.from_numpy(image).unsqueeze(0).to(device)  # (1,C,H,W)

    # ---- Forward ----
    logits = model(tensor)                 # (1,1,H,W)
    probs  = torch.sigmoid(logits)         # convert to probabilities

    prob_map = probs.squeeze().cpu().numpy()
    mask     = (prob_map > threshold).astype(np.uint8)

    return prob_map, mask


# ---------------------------------------------------------------------------
# Optional: save mask as GeoTIFF
# ---------------------------------------------------------------------------

def save_mask(mask, reference_path, save_path):
    """
    Save predicted mask as GeoTIFF using reference image metadata.
    """

    with rasterio.open(reference_path) as src:
        meta = src.meta.copy()

    meta.update({
        "count": 1,
        "dtype": "uint8"
    })

    with rasterio.open(save_path, "w", **meta) as dst:
        dst.write(mask, 1)

    print(f"Mask saved to {save_path}")