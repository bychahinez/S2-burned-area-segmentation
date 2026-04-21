"""
losses.py
---------
Loss function and evaluation metrics for binary segmentation.

BCEDiceLoss
-----------
  L = alpha * BCE  +  beta * Dice

  BCE  : Binary Cross-Entropy with logits (stable, no need for sigmoid outside)
  Dice : 1 - (2 * |P ∩ G|) / (|P| + |G|)
         Handles class imbalance and focuses on overlap.

Metrics
-------
  dice_score  : 2 * TP / (2*TP + FP + FN)
  iou_score   : TP / (TP + FP + FN)   (Jaccard index)
"""

import torch
import torch.nn as nn
import config


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy + Dice loss."""

    def __init__(
        self,
        alpha: float = config.ALPHA_BCE,
        beta: float = config.BETA_DICE,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

        # 🔥 IMPORTANT: use logits version (no sigmoid needed before)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        preds: torch.Tensor,   # (B, 1, H, W) – RAW logits
        targets: torch.Tensor, # (B, 1, H, W) – float {0, 1}
    ) -> torch.Tensor:

        # BCE on logits
        bce_loss = self.bce(preds, targets)

        # Dice on probabilities
        dice_loss = self._dice_loss(preds, targets)

        return self.alpha * bce_loss + self.beta * dice_loss

    def _dice_loss(self, preds, targets):
        # 🔥 convert logits → probabilities
        preds = torch.sigmoid(preds)

        preds_flat = preds.view(-1)
        targets_flat = targets.view(-1)

        intersection = (preds_flat * targets_flat).sum()

        dice = (2.0 * intersection + self.smooth) / \
               (preds_flat.sum() + targets_flat.sum() + self.smooth)

        return 1.0 - dice


# ---------------------------------------------------------------------------
# Metrics (NO gradient)
# ---------------------------------------------------------------------------

@torch.no_grad()
def dice_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = config.THRESHOLD,
    smooth: float = 1.0,
) -> float:
    """Dice / F1 score (returns Python float)."""

    # 🔥 convert logits → probabilities
    preds = torch.sigmoid(preds)

    preds_bin = (preds > threshold).float()

    preds_flat = preds_bin.view(-1)
    targets_flat = targets.view(-1)

    intersection = (preds_flat * targets_flat).sum()

    score = (2.0 * intersection + smooth) / \
            (preds_flat.sum() + targets_flat.sum() + smooth)

    return score.item()


@torch.no_grad()
def iou_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = config.THRESHOLD,
    smooth: float = 1.0,
) -> float:
    """Intersection over Union (Jaccard index)."""

    # 🔥 convert logits → probabilities
    preds = torch.sigmoid(preds)

    preds_bin = (preds > threshold).float()

    preds_flat = preds_bin.view(-1)
    targets_flat = targets.view(-1)

    intersection = (preds_flat * targets_flat).sum()
    union = preds_flat.sum() + targets_flat.sum() - intersection

    score = (intersection + smooth) / (union + smooth)

    return score.item()