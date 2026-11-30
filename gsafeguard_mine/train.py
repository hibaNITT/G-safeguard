from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from gsafeguard_mine.edge_gnn import EdgeFeaturedGNN


@dataclass(frozen=True)
class GraphTrainingExample:
    node_features: Tensor
    edge_index: Tensor
    edge_features: Tensor
    labels: Tensor


def train_model(
    model: EdgeFeaturedGNN,
    examples: Sequence[GraphTrainingExample],
    *,
    epochs: int = 50,
    learning_rate: float = 0.01,
) -> list[float]:
    if not examples:
        raise ValueError("At least one training example is required")
    if epochs < 1:
        raise ValueError("Epoch count must be at least one")
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive")

    for example in examples:
        if example.labels.shape != (example.node_features.shape[0],):
            raise ValueError("Each example needs one label per node")
        if not torch.isfinite(example.labels).all():
            raise ValueError("Training labels must be finite")
        if torch.any((example.labels < 0) | (example.labels > 1)):
            raise ValueError("Training labels must be between 0 and 1")
        if example.labels.device != example.node_features.device:
            raise ValueError("Labels and node features must be on the same device")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad()
        total_loss = model.classifier.weight.new_zeros(())
        node_count = 0
        for example in examples:
            logits = model(
                example.node_features,
                example.edge_index,
                example.edge_features,
            )
            labels = example.labels.to(dtype=logits.dtype)
            total_loss = total_loss + F.binary_cross_entropy_with_logits(
                logits,
                labels,
                reduction="sum",
            )
            node_count += labels.numel()

        mean_loss = total_loss / node_count
        mean_loss.backward()
        optimizer.step()
        history.append(float(mean_loss.detach()))
    return history
