import unittest

import torch

from gsafeguard_mine.data_generator import generate_dataset
from gsafeguard_mine.edge_gnn import EdgeFeaturedGNN
from gsafeguard_mine.utterance_graph import build_utterance_graph


class SyntheticGraphGNNTests(unittest.TestCase):
    def test_synthetic_agents_can_flow_through_graph_and_gnn(self) -> None:
        scenario = generate_dataset(
            scenario_count=2,
            topologies=("chain",),
            seed=5,
        )[1]
        graph = build_utterance_graph(scenario)
        node_positions = {
            node.agent_id: index for index, node in enumerate(graph.nodes)
        }
        edge_index = torch.tensor(
            [
                [node_positions[edge.source] for edge in graph.edges],
                [node_positions[edge.target] for edge in graph.edges],
            ],
            dtype=torch.long,
        )
        node_features = torch.ones((len(graph.nodes), 2))
        edge_features = torch.ones((len(graph.edges), 2))
        model = EdgeFeaturedGNN(input_dim=2)

        scores = model.predict_proba(node_features, edge_index, edge_features)

        self.assertEqual(len(graph.nodes), 4)
        self.assertEqual(len(graph.edges), 3)
        self.assertEqual(scores.shape, (4,))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertEqual(sum(node.is_attacked for node in graph.nodes), 1)


if __name__ == "__main__":
    unittest.main()
