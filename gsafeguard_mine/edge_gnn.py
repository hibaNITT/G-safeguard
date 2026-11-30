from __future__ import annotations

import torch
from torch import Tensor, nn


class EdgeFeaturedGNN(nn.Module):
    """A small edge-aware model that returns one risk score per node."""

    def __init__(self, input_dim: int, hidden_dim: int = 16) -> None:
        super().__init__()
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("Feature dimensions must be positive")

        self.input_dim = input_dim
        self.message = nn.Linear(input_dim * 2, hidden_dim)
        self.update = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        self._validate_inputs(node_features, edge_index, edge_features)

        source, target = edge_index
        edge_messages = torch.relu(
            self.message(
                torch.cat((node_features[source], edge_features), dim=-1)
            )
        )

        neighbor_mean = node_features.new_zeros(
            (node_features.shape[0], edge_messages.shape[-1])
        )
        neighbor_mean.index_add_(0, target, edge_messages)
        neighbor_count = node_features.new_zeros((node_features.shape[0], 1))
        neighbor_count.index_add_(
            0, target, node_features.new_ones((target.shape[0], 1))
        )
        neighbor_mean = neighbor_mean / neighbor_count.clamp_min(1)

        updated_nodes = torch.relu(
            self.update(torch.cat((node_features, neighbor_mean), dim=-1))
        )
        return self.classifier(updated_nodes).squeeze(-1)

    def predict_proba(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> Tensor:
        return torch.sigmoid(self(node_features, edge_index, edge_features))

    def _validate_inputs(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
    ) -> None:
        if node_features.ndim != 2 or node_features.shape[1] != self.input_dim:
            raise ValueError("Node feature shape does not match input_dim")
        if edge_index.shape != (2, edge_features.shape[0]):
            raise ValueError("edge_index must have shape [2, edge_count]")
        if edge_index.dtype != torch.long:
            raise ValueError("edge_index must use torch.long")
        if edge_features.shape[1:] != (self.input_dim,):
            raise ValueError("Edge feature shape does not match input_dim")
        if (
            node_features.device != edge_index.device
            or node_features.device != edge_features.device
        ):
            raise ValueError("All inputs must be on the same device")
        if edge_index.numel() and (
            edge_index.min().item() < 0
            or edge_index.max().item() >= node_features.shape[0]
        ):
            raise ValueError("edge_index contains an invalid node position")
