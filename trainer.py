"""
trainer.py
----------
Training, validation, and optional test evaluation for the U-Net burned area detector.

Features
--------
- Per-epoch logging of loss, Dice, IoU for train and validation splits
- ReduceLROnPlateau scheduler
- Early stopping based on validation Dice
- Saves best model weights by validation Dice
- Saves last model weights
- Saves training history and final metrics summary
"""

import os
import json
import time
import copy

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

import config
from losses import BCEDiceLoss, dice_score, iou_score


# ---------------------------------------------------------------------------
# Early stopping helper
# ---------------------------------------------------------------------------

class EarlyStopping:
    def __init__(
        self,
        patience: int = config.EARLY_STOP_PATIENCE,
        min_delta: float = 1e-5,
        mode: str = "max",
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.stop = False

    def __call__(self, current_score: float) -> bool:
        if self.best_score is None:
            self.best_score = current_score
            return False

        if self.mode == "max":
            improved = current_score > self.best_score + self.min_delta
        else:
            improved = current_score < self.best_score - self.min_delta

        if improved:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

        return self.stop


# ---------------------------------------------------------------------------
# Single epoch helpers
# ---------------------------------------------------------------------------

def _train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    n_batches = len(loader)

    for images, masks in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda")
        ):
            preds = model(images)   # raw logits
            loss = criterion(preds, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_dice += dice_score(preds.detach(), masks)
        total_iou += iou_score(preds.detach(), masks)

    return (
        total_loss / n_batches,
        total_dice / n_batches,
        total_iou / n_batches,
    )


@torch.no_grad()
def _evaluate_one_epoch(model, loader, criterion, device, desc="  Eval "):
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    n_batches = len(loader)

    for images, masks in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda")
        ):
            preds = model(images)   # raw logits
            loss = criterion(preds, masks)

        total_loss += loss.item()
        total_dice += dice_score(preds, masks)
        total_iou += iou_score(preds, masks)

    return {
        "loss": total_loss / n_batches,
        "dice": total_dice / n_batches,
        "iou": total_iou / n_batches,
    }


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    model,
    train_loader,
    val_loader,
    test_loader=None,
    num_epochs: int = config.NUM_EPOCHS,
    lr: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    device_str: str = config.DEVICE,
    checkpoint_path: str = config.CHECKPOINT_PATH,
    last_ckpt_path: str = config.LAST_CHECKPOINT,
    history_path: str = config.HISTORY_PATH,
    metrics_path: str = config.METRICS_PATH,
):
    """
    Full training loop.

    Returns
    -------
    history : dict
        Per-epoch train/validation metrics.
    final_metrics : dict
        Summary metrics for best validation performance and optional test performance.
    """
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    device = torch.device(device_str)
    model = model.to(device)

    criterion = BCEDiceLoss()
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",                      # because we monitor val_dice
        patience=config.LR_PATIENCE,
        factor=config.LR_FACTOR,
        min_lr=config.LR_MIN,
    )
    early_stop = EarlyStopping(
        patience=config.EARLY_STOP_PATIENCE,
        mode="max",
    )
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
        "train_iou": [],
        "val_iou": [],
        "lr": [],
    }

    best_val_dice = float("-inf")
    best_epoch = -1
    best_state = None
    best_val_metrics = None

    print(f"\n{'=' * 70}")
    print(f"Training on {device_str.upper()} | epochs={num_epochs} | lr={lr}")
    print(f"{'=' * 70}")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        tr_loss, tr_dice, tr_iou = _train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_metrics = _evaluate_one_epoch(
            model, val_loader, criterion, device, desc="  Val  "
        )

        scheduler.step(val_metrics["dice"])
        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["train_dice"].append(tr_dice)
        history["val_dice"].append(val_metrics["dice"])
        history["train_iou"].append(tr_iou)
        history["val_iou"].append(val_metrics["iou"])
        history["lr"].append(lr_now)

        print(
            f"Epoch [{epoch:3d}/{num_epochs}]  "
            f"Loss: {tr_loss:.4f}/{val_metrics['loss']:.4f}  "
            f"Dice: {tr_dice:.4f}/{val_metrics['dice']:.4f}  "
            f"IoU: {tr_iou:.4f}/{val_metrics['iou']:.4f}  "
            f"lr={lr_now:.2e}  t={elapsed:.1f}s"
        )

        # Save best model by validation Dice
        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_val_metrics = {
                "loss": val_metrics["loss"],
                "dice": val_metrics["dice"],
                "iou": val_metrics["iou"],
            }

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": best_state,
                    "val_loss": val_metrics["loss"],
                    "val_dice": val_metrics["dice"],
                    "val_iou": val_metrics["iou"],
                },
                checkpoint_path,
            )
            print(f"  ✓ Best model saved (val_dice={best_val_dice:.4f})")

        # Early stopping by validation Dice
        if early_stop(val_metrics["dice"]):
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

    # Save last epoch state
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_loss": val_metrics["loss"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
        },
        last_ckpt_path,
    )

    # Restore best weights before any final evaluation
    if best_state is not None:
        model.load_state_dict(best_state)

    final_metrics = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_metrics["loss"] if best_val_metrics else None,
        "best_val_dice": best_val_metrics["dice"] if best_val_metrics else None,
        "best_val_iou": best_val_metrics["iou"] if best_val_metrics else None,
    }

    # Optional final test evaluation
    if test_loader is not None:
        test_metrics = _evaluate_one_epoch(
            model, test_loader, criterion, device, desc="  Test "
        )
        final_metrics["test_loss"] = test_metrics["loss"]
        final_metrics["test_dice"] = test_metrics["dice"]
        final_metrics["test_iou"] = test_metrics["iou"]

    # Save history
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # Save final metrics summary
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"\nTraining complete.")
    print(f"Best epoch         : {best_epoch}")
    print(f"Best val Dice      : {best_val_dice:.4f}")
    print(f"Best checkpoint    : {checkpoint_path}")
    print(f"Last checkpoint    : {last_ckpt_path}")
    print(f"History saved to   : {history_path}")
    print(f"Metrics saved to   : {metrics_path}")

    if test_loader is not None:
        print(
            f"Test metrics       : "
            f"loss={final_metrics['test_loss']:.4f}, "
            f"dice={final_metrics['test_dice']:.4f}, "
            f"iou={final_metrics['test_iou']:.4f}"
        )

    return history, final_metrics