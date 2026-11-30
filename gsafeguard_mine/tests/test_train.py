import unittest

import torch

from gsafeguard_mine.edge_gnn import EdgeFeaturedGNN
from gsafeguard_mine.train import GraphTrainingExample, train_model


class TrainModelTests(unittest.TestCase):
    def test_training_reduces_loss_on_a_small_toy_graph(self) -> None:
        torch.manual_seed(7)
        model = EdgeFeaturedGNN(input_dim=2, hidden_dim=8)
        example = GraphTrainingExample(
            node_features=torch.tensor(
                [[0.0, 0.0], [1.0, 1.0], [0.0, 0.2], [0.1, 0.0]]
            ),
            edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
            edge_features=torch.tensor(
                [[0.2, 0.1], [1.0, 0.8], [0.1, 0.2]]
            ),
            labels=torch.tensor([0.0, 1.0, 0.0, 0.0]),
        )
        initial_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(
                example.node_features,
                example.edge_index,
                example.edge_features,
            ),
            example.labels,
        ).item()

        losses = train_model(model, [example], epochs=50, learning_rate=0.03)

        self.assertEqual(len(losses), 50)
        self.assertLess(losses[-1], initial_loss)

    def test_requires_examples_and_valid_labels(self) -> None:
        model = EdgeFeaturedGNN(input_dim=2)
        with self.assertRaisesRegex(ValueError, "training example"):
            train_model(model, [])

        example = GraphTrainingExample(
            node_features=torch.ones((2, 2)),
            edge_index=torch.empty((2, 0), dtype=torch.long),
            edge_features=torch.empty((0, 2)),
            labels=torch.tensor([0.0]),
        )
        with self.assertRaisesRegex(ValueError, "one label per node"):
            train_model(model, [example])


if __name__ == "__main__":
    unittest.main()
