"""Lightweight PyTorch architectures for ThermalSceneNet and ThermalActionNet."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DWSepConvBNReLU(nn.Module):
    """Depthwise-separable 3x3 block for fast 160x120 CPU inference."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class ConvBNReLU(nn.Module):
    """Standard 3x3 Conv + BatchNorm + ReLU block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ThermalSceneNet(nn.Module):
    """Compact U-Net separating background / bed+warmth / person with center & offset heads.

    Input:  x (B, 6, 120, 160)
    Outputs:
      - sem_logits:    (B, 3, 120, 160)
      - center_logits: (B, 2, 60, 80)   [ch0=body center, ch1=head]
      - offset_map:    (B, 2, 60, 80)   [dx/40, dy/40 toward center]
    """

    def __init__(self, in_ch: int = 6, widths: tuple[int, int, int, int] = (12, 24, 48, 64)) -> None:
        super().__init__()
        w1, w2, w3, w4 = widths

        # Stage 1: full resolution (120x160)
        self.enc1 = nn.Sequential(
            ConvBNReLU(in_ch, w1, stride=1),
            DWSepConvBNReLU(w1, w1, stride=1),
        )
        # Stage 2: half resolution (60x80)
        self.enc2 = nn.Sequential(
            DWSepConvBNReLU(w1, w2, stride=2),
            DWSepConvBNReLU(w2, w2, stride=1),
        )
        # Stage 3: quarter resolution (30x40) - dense 3x3 retains rich spatial context cleanly
        self.enc3 = nn.Sequential(
            ConvBNReLU(w2, w3, stride=2),
            ConvBNReLU(w3, w3, stride=1),
        )
        # Stage 4: bottleneck (15x20)
        self.enc4 = nn.Sequential(
            ConvBNReLU(w3, w4, stride=2),
            ConvBNReLU(w4, w4, stride=1),
        )

        # Decoder 4 -> 3 (30x40)
        self.up4_reduce = nn.Sequential(
            nn.Conv2d(w4 + w3, w3, kernel_size=1, bias=False),
            nn.BatchNorm2d(w3),
            nn.ReLU(inplace=True),
        )
        self.dec3 = ConvBNReLU(w3, w3, stride=1)

        # Decoder 3 -> 2 (60x80)
        self.up3_reduce = nn.Sequential(
            nn.Conv2d(w3 + w2, w2, kernel_size=1, bias=False),
            nn.BatchNorm2d(w2),
            nn.ReLU(inplace=True),
        )
        self.dec2 = DWSepConvBNReLU(w2, w2, stride=1)

        # Center/head + offset heads at 60x80
        self.center_head = nn.Sequential(
            DWSepConvBNReLU(w2, w2, stride=1),
            nn.Conv2d(w2, 2, kernel_size=1),
        )
        self.offset_head = nn.Sequential(
            DWSepConvBNReLU(w2, w2, stride=1),
            nn.Conv2d(w2, 2, kernel_size=1),
        )

        # Decoder 2 -> 1 (120x160)
        self.up2_reduce = nn.Sequential(
            nn.Conv2d(w2 + w1, w1, kernel_size=1, bias=False),
            nn.BatchNorm2d(w1),
            nn.ReLU(inplace=True),
        )
        self.dec1 = DWSepConvBNReLU(w1, w1, stride=1)
        self.sem_head = nn.Conv2d(w1, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.enc4(s3)

        u3 = F.interpolate(b, scale_factor=2.0, mode="nearest")
        d3 = self.dec3(self.up4_reduce(torch.cat([u3, s3], dim=1)))

        u2 = F.interpolate(d3, scale_factor=2.0, mode="nearest")
        feat_half = self.dec2(self.up3_reduce(torch.cat([u2, s2], dim=1)))

        center_logits = self.center_head(feat_half)
        offset_map = self.offset_head(feat_half)

        u1 = F.interpolate(feat_half, scale_factor=2.0, mode="nearest")
        d1 = self.dec1(self.up2_reduce(torch.cat([u1, s1], dim=1)))
        sem_logits = self.sem_head(d1)

        return sem_logits, center_logits, offset_map


class CausalTCNBlock(nn.Module):
    """Causal dilated 1D conv residual block over fixed-length track windows."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.pad = (3 - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.act(self.bn1(self.conv1(h)))
        h = self.drop(h)
        h = F.pad(h, (self.pad, 0))
        h = self.bn2(self.conv2(h))
        return self.act(x + h)


class ThermalActionNet(nn.Module):
    """Causal dilated 1D-TCN classifying track posture and fall/care action probs.

    Input: seq (N, 16, 18) float32
    Outputs:
      - posture_logits: (N, 4) -> STANDING, SITTING, LYING_IN_BED, LYING_FLOOR
      - action_logits:  (N, 3) -> fall_impact, fall_down, bed_care
    """

    def __init__(
        self,
        in_dim: int = 18,
        channels: int = 32,
        num_postures: int = 4,
        num_actions: int = 3,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            CausalTCNBlock(channels, dilation=1, dropout=0.05),
            CausalTCNBlock(channels, dilation=2, dropout=0.05),
            CausalTCNBlock(channels, dilation=4, dropout=0.05),
        )
        self.posture_head = nn.Linear(channels * 2, num_postures)
        self.action_head = nn.Linear(channels * 2, num_actions)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # (N, T, C) -> (N, C, T)
        valid_mask = seq[:, :, -1:].clamp(0.0, 1.0).transpose(1, 2)  # (N, 1, T)
        x = seq.transpose(1, 2)
        h = self.blocks(self.stem(x))
        last = h[:, :, -1]
        pooled = (h * valid_mask).sum(dim=2) / valid_mask.sum(dim=2).clamp_min(1.0)
        feat = torch.cat([last, pooled], dim=1)
        return self.posture_head(feat), self.action_head(feat)
