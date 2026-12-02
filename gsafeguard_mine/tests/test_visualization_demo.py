import unittest

from demos.visualize_scenario import remove_flagged_outgoing_edges
from gsafeguard_mine.data_generator import generate_dataset
from gsafeguard_mine.utterance_graph import build_utterance_graph


class RemoveFlaggedOutgoingEdgesTests(unittest.TestCase):
    def test_removes_only_flagged_agents_outgoing_edges(self) -> None:
        scenario = generate_dataset(
            scenario_count=2,
            topologies=("complete",),
            seed=13,
        )[1]
        graph = build_utterance_graph(scenario)
        flagged = {node.agent_id for node in graph.nodes if node.is_attacked}

        pruned = remove_flagged_outgoing_edges(graph, flagged)

        self.assertTrue(flagged)
        self.assertEqual(
            pruned.edges,
            tuple(edge for edge in graph.edges if edge.source not in flagged),
        )
        self.assertTrue(
            any(
                edge.target in flagged and edge.source not in flagged
                for edge in pruned.edges
            )
        )
        self.assertEqual(len(graph.edges), len(graph.nodes) * (len(graph.nodes) - 1))
        self.assertEqual(pruned.nodes, graph.nodes)

    def test_rejects_unknown_flagged_agent(self) -> None:
        graph = build_utterance_graph(generate_dataset(scenario_count=1)[0])

        with self.assertRaisesRegex(ValueError, "Unknown flagged"):
            remove_flagged_outgoing_edges(graph, {"missing-agent"})


if __name__ == "__main__":
    unittest.main()
