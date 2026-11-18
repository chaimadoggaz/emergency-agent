"""Recurrent classifiers (GRU / LSTM) for vital-sign sequences."""

from __future__ import annotations

import torch
from torch import nn

from .constants import LABELS


class RecurrentClassifier(nn.Module):
    """Small GRU or LSTM followed by a linear layer over the last hidden state."""

    def __init__(
        self,
        cell: str = "gru",
        input_size: int = 6,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.2,
        num_classes: int = len(LABELS),
    ) -> None:
        super().__init__()
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn_cls(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, time, features) -> logits (batch, num_classes)."""
        out, _ = self.rnn(x)
        return self.head(self.dropout(out[:, -1]))


def model_from_checkpoint(ckpt: dict) -> RecurrentClassifier:
    """Rebuild a trained model (in eval mode) from a checkpoint dict."""
    cfg = ckpt["config"]
    model = RecurrentClassifier(
        cell=ckpt["cell"],
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
