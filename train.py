"""
train.py
--------
Main entry point for training and evaluating the burned area segmentation model.

Run this file to:
  1. Build train/val/test DataLoaders
  2. Instantiate the U-Net
  3. Train with BCE + Dice loss
  4. Save best and last checkpoints
  5. Save training history and final metrics

Usage
-----
  python train.py
  python train.py --epochs 50 --lr 1e-4 --batch_size 32
"""

import argparse
import os

import config
from dataset import build_dataloaders
from model import UNet
from trainer import train


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train U-Net for burned area detection on Sentinel-2 data"
    )
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 70)
    print("Burned Area Detection – Sentinel-2 U-Net")
    print("=" * 70)
    print(f"Device       : {args.device.upper()}")
    print(f"Dataset dir  : {config.DATASET_DIR}")
    print(f"Images dir   : {config.TRAIN_IMAGES_DIR}")
    print(f"Masks dir    : {config.TRAIN_MASKS_DIR}")
    print(f"Epochs       : {args.epochs}")
    print(f"Batch size   : {args.batch_size}")
    print(f"LR           : {args.lr}")
    print("=" * 70 + "\n")

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Data
    # ------------------------------------------------------------------ #
    train_loader, val_loader, test_loader = build_dataloaders(
        image_dir=config.TRAIN_IMAGES_DIR,
        mask_dir=config.TRAIN_MASKS_DIR,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=config.PIN_MEMORY,
        seed=config.RANDOM_SEED,
    )

    # ------------------------------------------------------------------ #
    # 2. Model
    # ------------------------------------------------------------------ #
    model = UNet(
        in_channels=config.NUM_CHANNELS,
        out_channels=1,
        features=config.UNET_FEATURES,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"U-Net trainable parameters: {n_params:,}\n")

    # ------------------------------------------------------------------ #
    # 3. Train + evaluate
    # ------------------------------------------------------------------ #
    history, final_metrics = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY,
        device_str=args.device,
        checkpoint_path=config.CHECKPOINT_PATH,
        last_ckpt_path=config.LAST_CHECKPOINT,
        history_path=config.HISTORY_PATH,
        metrics_path=config.METRICS_PATH,
    )

    # ------------------------------------------------------------------ #
    # 4. Final summary
    # ------------------------------------------------------------------ #
    print("\nTraining finished successfully.")
    print(f"Best checkpoint : {config.CHECKPOINT_PATH}")
    print(f"Last checkpoint : {config.LAST_CHECKPOINT}")
    print(f"History file    : {config.HISTORY_PATH}")
    print(f"Metrics file    : {config.METRICS_PATH}")

    if "best_val_dice" in final_metrics:
        print(f"Best val Dice   : {final_metrics['best_val_dice']:.4f}")
    if "best_val_iou" in final_metrics:
        print(f"Best val IoU    : {final_metrics['best_val_iou']:.4f}")
    if "test_dice" in final_metrics:
        print(f"Test Dice       : {final_metrics['test_dice']:.4f}")
    if "test_iou" in final_metrics:
        print(f"Test IoU        : {final_metrics['test_iou']:.4f}")


if __name__ == "__main__":
    main()