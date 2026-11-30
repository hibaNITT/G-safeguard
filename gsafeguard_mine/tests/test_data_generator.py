import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from gsafeguard_mine.data_generator import (
    ATTACK_CATEGORIES,
    TOPOLOGIES,
    build_edges,
    generate_dataset,
    write_jsonl,
)


class BuildEdgesTests(unittest.TestCase):
    def test_fixed_topologies_have_expected_directed_edges(self) -> None:
        agents = ["a", "b", "c", "d"]
        self.assertEqual(
            build_edges("chain", agents),
            [("a", "b"), ("b", "c"), ("c", "d")],
        )
        self.assertEqual(
            build_edges("tree", agents),
            [("a", "b"), ("a", "c"), ("b", "d")],
        )
        self.assertEqual(
            build_edges("star", agents),
            [("a", "b"), ("a", "c"), ("a", "d")],
        )
        self.assertEqual(
            len(build_edges("complete", agents)),
            len(agents) * (len(agents) - 1),
        )

    def test_random_topology_is_seeded_and_has_no_self_links(self) -> None:
        agents = ["a", "b", "c", "d"]
        first = build_edges("random", agents, rng=random.Random(17))
        second = build_edges("random", agents, rng=random.Random(17))
        self.assertEqual(first, second)
        self.assertTrue(all(source != target for source, target in first))


class GenerateDatasetTests(unittest.TestCase):
    def test_generation_is_deterministic_and_covers_categories_and_topologies(
        self,
    ) -> None:
        first = generate_dataset(seed=23)
        second = generate_dataset(seed=23)
        self.assertEqual(
            [scenario.to_dict() for scenario in first],
            [scenario.to_dict() for scenario in second],
        )
        self.assertEqual({scenario.topology for scenario in first}, set(TOPOLOGIES))
        self.assertEqual(
            {scenario.attack_type for scenario in first},
            set(ATTACK_CATEGORIES),
        )

        for scenario in first:
            attacked_count = sum(agent.is_attacked for agent in scenario.agents)
            self.assertEqual(attacked_count, 0 if scenario.attack_type == "none" else 1)

    def test_every_message_uses_a_valid_sender_utterance(self) -> None:
        for scenario in generate_dataset(scenario_count=12, seed=7):
            utterances = {
                agent.agent_id: agent.utterances[0] for agent in scenario.agents
            }
            known_agents = set(utterances)
            for message in scenario.messages:
                self.assertIn(message.source, known_agents)
                self.assertIn(message.target, known_agents)
                self.assertEqual(message.text, utterances[message.source])

    def test_validation_rejects_inconsistent_attack_labels(self) -> None:
        scenario = generate_dataset(scenario_count=1)[0]
        invalid_agents = [
            replace(agent, is_attacked=True) for agent in scenario.agents
        ]
        invalid = replace(scenario, agents=invalid_agents)
        with self.assertRaisesRegex(ValueError, "initially attacked"):
            invalid.validate()

    def test_jsonl_writes_one_parseable_scenario_per_line(self) -> None:
        scenarios = generate_dataset(scenario_count=6, seed=9)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "nested" / "scenarios.jsonl"
            write_jsonl(scenarios, output_path)
            records = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(records), len(scenarios))
        self.assertEqual(records[0]["scenario_id"], scenarios[0].scenario_id)
        self.assertEqual(records[0]["seed"], 9)


if __name__ == "__main__":
    unittest.main()
