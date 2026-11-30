import unittest

import torch

from gsafeguard_mine.edge_gnn import EdgeFeaturedGNN


class EdgeFeaturedGNNTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)
        self.model = EdgeFeaturedGNN(input_dim=3, hidden_dim=5)
        self.node_features = torch.tensor(
            [[1.0, 0.0, 0.5], [0.0, 1.0, 0.25], [0.5, 0.5, 1.0]]
        )
        self.edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        self.edge_features = torch.tensor(
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        )

    def test_returns_a_risk_probability_for_each_agent(self) -> None:
        probabilities = self.model.predict_proba(
            self.node_features, self.edge_index, self.edge_features
        )

        self.assertEqual(probabilities.shape, (3,))
        self.assertTrue(torch.all(probabilities >= 0))
        self.assertTrue(torch.all(probabilities <= 1))

    def test_uses_edge_features(self) -> None:
        original = self.model(
            self.node_features, self.edge_index, self.edge_features
        )
        changed = self.model(
            self.node_features,
            self.edge_index,
            self.edge_features + 10,
        )

        self.assertFalse(torch.allclose(original, changed))

    def test_nodes_without_incoming_edges_still_get_scores(self) -> None:
        no_edges = torch.empty((2, 0), dtype=torch.long)
        no_edge_features = torch.empty((0, 3))

        probabilities = self.model.predict_proba(
            self.node_features, no_edges, no_edge_features
        )

        self.assertEqual(probabilities.shape, (3,))
        self.assertTrue(torch.isfinite(probabilities).all())

    def test_rejects_mismatched_feature_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "Edge feature shape"):
            self.model(
                self.node_features,
                self.edge_index,
                torch.ones((2, 2)),
            )


if __name__ == "__main__":
    unittest.main()
