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
