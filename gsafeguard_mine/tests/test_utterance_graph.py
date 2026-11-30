import unittest
from dataclasses import replace

from gsafeguard_mine.data_generator import MessageRecord, generate_dataset
from gsafeguard_mine.utterance_graph import (
    GraphEdge,
    UtteranceGraph,
    build_utterance_graph,
)


class BuildUtteranceGraphTests(unittest.TestCase):
    def test_graph_keeps_node_history_and_training_labels_separate(self) -> None:
        scenario = next(
            item
            for item in generate_dataset(scenario_count=20, seed=3)
            if item.attack_type != "none"
        )
        attacked_agent = next(
            agent for agent in scenario.agents if agent.is_attacked
        )
        updated_agents = [
            replace(agent, utterances=["earlier note", "current note"])
            if agent.agent_id == attacked_agent.agent_id
            else agent
            for agent in scenario.agents
        ]
        graph = build_utterance_graph(replace(scenario, agents=updated_agents))

        node = next(
            item for item in graph.nodes if item.agent_id == attacked_agent.agent_id
        )
        self.assertEqual(node.utterance_history, ("earlier note", "current note"))
        self.assertTrue(node.is_attacked)
        self.assertNotIn("attack_type", node.__dict__)

    def test_messages_are_grouped_by_ordered_pair_without_merging_reverse_edge(
        self,
    ) -> None:
        scenario = generate_dataset(scenario_count=1, seed=5)[0]
        forward = scenario.messages[0]
        messages = [
            *scenario.messages,
            MessageRecord(
                round_index=0,
                source=forward.source,
                target=forward.target,
                text="second message on the same link",
            ),
            MessageRecord(
                round_index=0,
                source=forward.target,
                target=forward.source,
                text="message in the reverse direction",
            ),
        ]
        graph = build_utterance_graph(replace(scenario, messages=messages))

        forward_edge = next(
            edge
            for edge in graph.edges
            if edge.source == forward.source and edge.target == forward.target
        )
        reverse_edge = next(
            edge
            for edge in graph.edges
            if edge.source == forward.target and edge.target == forward.source
        )
        self.assertEqual(len(forward_edge.message_history), 2)
        self.assertEqual(forward_edge.round_history, (0, 0))
        self.assertEqual(
            reverse_edge.message_history, ("message in the reverse direction",)
        )

    def test_graph_validation_rejects_unknown_edge_endpoint(self) -> None:
        graph = build_utterance_graph(generate_dataset(scenario_count=1)[0])
        invalid = replace(
            graph,
            edges=(
                GraphEdge(
                    source=graph.nodes[0].agent_id,
                    target="unknown-agent",
                    message_history=("orphan message",),
                    round_history=(0,),
                ),
            ),
        )
        with self.assertRaisesRegex(ValueError, "endpoint"):
            invalid.validate()


if __name__ == "__main__":
    unittest.main()
