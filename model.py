"""
model.py
--------
Pure-PyTorch U-Net for binary semantic segmentation.

Architecture
------------
Encoder    : 4 downsampling blocks (Conv → BN → ReLU) × 2 + MaxPool
Bottleneck : double convolution at the deepest level
Decoder    : 4 upsampling blocks (TransposeConv → concat skip → Conv × 2)
Head       : 1×1 Conv

Input  : (B, C_in, 128, 128)
Output : (B, 1,    128, 128) raw logits
"""

import torch
import torch.nn as nn
import config


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """Two sequential Conv2d → BatchNorm → ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """DoubleConv followed by MaxPool2d. Returns both the skip tensor and the pooled tensor."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor):
        skip = self.conv(x)
        down = self.pool(skip)
        return skip, down


class DecoderBlock(nn.Module):
    """TransposeConv upsample → concatenate skip → DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)

        if x.shape != skip.shape:
            skip = self._crop(skip, x)

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

    @staticmethod
    def _crop(skip: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _, _, h, w = target.shape
        _, _, hs, ws = skip.shape
        dh = (hs - h) // 2
        dw = (ws - w) // 2
        return skip[:, :, dh:dh + h, dw:dw + w]


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------

class UNet(nn.Module):
    """
    Parameters
    ----------
    in_channels  : number of input spectral bands
    out_channels : number of output classes (1 for binary segmentation)
    features     : list of feature sizes per encoder level
    """

    def __init__(
        self,
        in_channels: int = config.NUM_CHANNELS,
        out_channels: int = 1,
        features: list = None,
    ):
        super().__init__()

        if features is None:
            features = config.UNET_FEATURES

        self.encoders = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoders.append(EncoderBlock(ch, f))
            ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        ch = features[-1] * 2

        self.decoders = nn.ModuleList()
        for f in reversed(features):
            self.decoders.append(DecoderBlock(ch, f))
            ch = f

        self.head = nn.Conv2d(ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []

        for enc in self.encoders:
            skip, x = enc(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec(x, skip)

        return self.head(x)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

def _test():
    device = torch.device(config.DEVICE)
    model = UNet().to(device)
    dummy = torch.randn(2, config.NUM_CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE).to(device)
    out = model(dummy)

    assert out.shape == (2, 1, config.IMAGE_SIZE, config.IMAGE_SIZE), \
        f"Unexpected output shape: {out.shape}"

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"U-Net output shape : {out.shape}")
    print(f"Trainable params   : {n_params:,}")


if __name__ == "__main__":
    _test()