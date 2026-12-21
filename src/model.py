"""PyTorch CNN and CRNN architectures for Handwritten Character & Word Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class HandwrittenCharCNN(nn.Module):
    """Deep Convolutional Neural Network for 28x28 handwritten character classification."""

    def __init__(self, num_classes: int = 47, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Dropout2d(dropout * 0.3),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),  # 7x7
            nn.Dropout2d(dropout * 0.4),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResidualSEBlock2D(nn.Module):
    """2D Residual Convolutional Block with Squeeze-and-Excitation channel attention."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(out_ch // 8, 8), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(out_ch // 8, 8), out_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = out * self.se(out)
        return self.act(out + self.shortcut(x))


class HandwrittenResNetSE(nn.Module):
    """Compact SE-ResNet2D architecture with DualAvg/Max spatial pooling for 28x28 characters."""

    def __init__(self, num_classes: int = 47, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.stage1 = ResidualSEBlock2D(24, 32, dropout=dropout * 0.25)
        self.pool1 = nn.MaxPool2d(2)  # 14x14
        self.stage2 = ResidualSEBlock2D(32, 64, dropout=dropout * 0.35)
        self.pool2 = nn.MaxPool2d(2)  # 7x7
        self.stage3 = ResidualSEBlock2D(64, 96, dropout=dropout * 0.45)
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.max_pool = nn.AdaptiveMaxPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 4 * 2, 192),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool1(self.stage1(self.stem(x)))
        h = self.pool2(self.stage2(h))
        h = self.stage3(h)
        pooled = torch.cat([self.avg_pool(h), self.max_pool(h)], dim=1)
        return self.classifier(pooled)


def build_char_model(arch: str, num_classes: int = 47, dropout: float = 0.25) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet_se":
        return HandwrittenResNetSE(num_classes=num_classes, dropout=dropout)
    if arch == "cnn":
        return HandwrittenCharCNN(num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unknown character model architecture '{arch}'. Choose 'resnet_se' or 'cnn'.")


class HandwrittenCRNN(nn.Module):
    """CRNN (CNN + Bidirectional LSTM) for variable-width word/sequence recognition (CTC-ready)."""

    def __init__(self, num_classes: int = 47, hidden_size: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # H=14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # H=7
            nn.Conv2d(64, 128, kernel_size=(7, 3), padding=(0, 1)),  # collapses H=7 -> H=1
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.25,
        )
        self.head = nn.Linear(hidden_size * 2, num_classes + 1)  # +1 for CTC blank token

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, 28, width)
        feat = self.cnn(x).squeeze(2)  # (batch, 128, width')
        seq = feat.transpose(1, 2)  # (batch, width', 128)
        rnn_out, _ = self.rnn(seq)
        return self.head(rnn_out)  # (batch, width', num_classes + 1)
