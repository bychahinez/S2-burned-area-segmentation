#dataset.py
from pathlib import Path
import random

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF

import config


# ---------------------------------------------------------------------------
# Helper – read GeoTIFF
# ---------------------------------------------------------------------------

def read_geotiff(path: str) -> np.ndarray:
    """Read GeoTIFF → float32 array (C, H, W)"""
    with rasterio.open(path) as src:
        arr = src.read()
    return arr.astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class BurnedAreaDataset(Dataset):
    def __init__(self, image_dir: str, mask_dir: str):
        super().__init__()

        self.image_dir = Path(image_dir)
        self.mask_dir  = Path(mask_dir)

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {self.image_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask dir not found: {self.mask_dir}")

        image_paths = sorted(self.image_dir.glob("*.tif"))
        mask_paths  = sorted(self.mask_dir.glob("*.tif"))

        if not image_paths:
            raise ValueError("No image files found.")
        if not mask_paths:
            raise ValueError("No mask files found.")

        # Match by filename stem
        mask_dict = {p.stem: p for p in mask_paths}
        self.image_paths = [p for p in image_paths if p.stem in mask_dict]
        self.mask_paths  = [mask_dict[p.stem] for p in self.image_paths]

        if not self.image_paths:
            raise ValueError("No matching image-mask pairs found.")

        print(f"Dataset loaded: {len(self.image_paths)} samples")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # ---- IMAGE ----
        image = read_geotiff(str(self.image_paths[idx]))   # (C, H, W)
        image = image / 65535.0
        image = np.clip(image, 0.0, 1.0)

        # ---- MASK ----
        mask = read_geotiff(str(self.mask_paths[idx]))

        if mask.ndim == 3:
            mask = mask[0]  # (H, W)

        mask = mask.astype(np.float32)  # already 0/1

        # ---- TO TENSOR ----
        image = torch.from_numpy(image)                 # (C, H, W)
        mask  = torch.from_numpy(mask).unsqueeze(0)     # (1, H, W)

        return image, mask


# ---------------------------------------------------------------------------
# Dataset wrapper for subsets + augmentation
# ---------------------------------------------------------------------------

class _SubsetWithAugmentation(Dataset):
    def __init__(self, base_dataset, indices, augment=False):
        self.base = base_dataset
        self.indices = indices
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, mask = self.base[self.indices[idx]]

        if self.augment:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask  = TF.hflip(mask)

            if random.random() > 0.5:
                image = TF.vflip(image)
                mask  = TF.vflip(mask)

        return image, mask


# ---------------------------------------------------------------------------
# DataLoader factory (train / val / test)
# ---------------------------------------------------------------------------

def build_dataloaders(
    image_dir=None,
    mask_dir=None,
    batch_size=config.BATCH_SIZE,
    num_workers=config.NUM_WORKERS,
    pin_memory=config.PIN_MEMORY,
    seed=config.RANDOM_SEED,
):
    image_dir = image_dir or config.TRAIN_IMAGES_DIR
    mask_dir  = mask_dir  or config.TRAIN_MASKS_DIR

    full_dataset = BurnedAreaDataset(image_dir, mask_dir)

    n_total = len(full_dataset)
    n_train = int(config.TRAIN_SPLIT * n_total)
    n_val   = int(config.VAL_SPLIT * n_total)
    n_test  = n_total - n_train - n_val

    generator = torch.Generator().manual_seed(seed)

    train_subset, val_subset, test_subset = random_split(
        full_dataset,
        [n_train, n_val, n_test],
        generator=generator
    )

    train_dataset = _SubsetWithAugmentation(full_dataset, train_subset.indices, augment=True)
    val_dataset   = _SubsetWithAugmentation(full_dataset, val_subset.indices, augment=False)
    test_dataset  = _SubsetWithAugmentation(full_dataset, test_subset.indices, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    print(f"Split: train={n_train}, val={n_val}, test={n_test}")

    return train_loader, val_loader, test_loader