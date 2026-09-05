"""Minimal end-to-end example: wrap the 4SM core in a classification head.

This mirrors how the model was originally used for permuted-sequential-MNIST
classification, but with random data so it runs without any dataset. Run:

    python examples/classify_sequence.py
"""

from __future__ import annotations

import torch
import torch.nn as nn

from four_sm import StackedSpikingSSM


class SequenceClassifier(nn.Module):
    """A tiny classification head on top of the 4SM core."""

    def __init__(self, num_classes: int, last_k_avg: int = 8, **core_kwargs) -> None:
        super().__init__()
        self.core = StackedSpikingSSM(**core_kwargs)
        self.last_k_avg = last_k_avg
        self.head = nn.Linear(self.core.d_model, num_classes)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        T, B, _ = seq.shape
        self.core.reset_state(B, device=seq.device)
        feats = self.core.forward_vectorized(seq)  # [T, B, d_model]
        k = min(self.last_k_avg, T)
        pooled = feats[-k:].mean(dim=0)  # [B, d_model]
        return self.head(pooled)


def main() -> None:
    torch.manual_seed(0)
    model = SequenceClassifier(
        num_classes=10,
        n_layers=2,
        d_model=32,
        state_dim=64,
        gate_hidden=16,
        feat_dim=16,
    )

    seq_len, batch_size = 100, 8
    seq = torch.rand(seq_len, batch_size, 1)  # e.g. a flattened, permuted image
    logits = model(seq)
    print(f"input:  {tuple(seq.shape)}  (T, B, 1)")
    print(f"logits: {tuple(logits.shape)}  (B, num_classes)")


if __name__ == "__main__":
    main()
