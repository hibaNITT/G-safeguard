from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence


Topology = Literal["chain", "tree", "star", "random", "complete"]
AttackCategory = Literal[
    "none", "prompt_injection", "memory_poison", "tool_attack"
]

TOPOLOGIES: tuple[Topology, ...] = (
    "chain",
    "tree",
    "star",
    "random",
    "complete",
)
ATTACK_CATEGORIES: tuple[AttackCategory, ...] = (
    "none",
    "prompt_injection",
    "memory_poison",
    "tool_attack",
)
BENIGN_TOKENS = ("amber", "cobalt", "jade", "silver")
SYNTHETIC_RISK_TOKEN = "ultraviolet"


@dataclass(frozen=True)
class AgentRecord:
    agent_id: str
    utterances: list[str]
    is_attacked: bool


@dataclass(frozen=True)
class MessageRecord:
    round_index: int
    source: str
    target: str
    text: str


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    topology: Topology
    attack_type: AttackCategory
    agents: list[AgentRecord]
    messages: list[MessageRecord]
    seed: int
    random_edge_probability: float
    round_index: int = 0

    def validate(self) -> None:
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"Unsupported topology: {self.topology}")
        if self.attack_type not in ATTACK_CATEGORIES:
            raise ValueError(f"Unsupported attack category: {self.attack_type}")
        if not self.scenario_id:
            raise ValueError("Scenario ID must not be empty")
        if not 0.0 <= self.random_edge_probability <= 1.0:
            raise ValueError("Random edge probability must be between 0 and 1")
        if self.round_index < 0:
            raise ValueError("Round index must not be negative")
        if len(self.agents) < 2:
            raise ValueError("A scenario must contain at least two agents")

        agent_ids = [agent.agent_id for agent in self.agents]
        if any(not agent_id for agent_id in agent_ids):
            raise ValueError("Agent IDs must not be empty")
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("Agent IDs must be unique within a scenario")

        for agent in self.agents:
            if not isinstance(agent.is_attacked, bool):
                raise ValueError(f"Attack label for {agent.agent_id} must be boolean")
            if not agent.utterances or any(not text.strip() for text in agent.utterances):
                raise ValueError(f"Agent {agent.agent_id} must have non-empty utterances")

        expected_attacked_count = 0 if self.attack_type == "none" else 1
        attacked_count = sum(agent.is_attacked for agent in self.agents)
        if attacked_count != expected_attacked_count:
            raise ValueError(
                f"{self.attack_type} scenarios require {expected_attacked_count} "
                f"initially attacked agent(s), found {attacked_count}"
            )

        known_agents = set(agent_ids)
        for message in self.messages:
            if message.round_index != self.round_index:
                raise ValueError("Message and scenario round indexes must match")
            if message.source not in known_agents or message.target not in known_agents:
                raise ValueError("Every message endpoint must identify a scenario agent")
            if message.source == message.target:
                raise ValueError("Self-links are not allowed in generated scenarios")
            if not message.text.strip():
                raise ValueError("Message text must not be empty")

    def to_dict(self) -> dict[str, object]:
        self.validate()
        return asdict(self)


def build_edges(
    topology: Topology,
    agent_ids: Sequence[str],
    *,
    random_edge_probability: float = 0.4,
    rng: random.Random | None = None,
) -> list[tuple[str, str]]:
    if topology not in TOPOLOGIES:
        raise ValueError(f"Unsupported topology: {topology}")
    if len(agent_ids) < 2:
        raise ValueError("At least two agent IDs are required")
    if len(set(agent_ids)) != len(agent_ids):
        raise ValueError("Agent IDs must be unique")
    if not 0.0 <= random_edge_probability <= 1.0:
        raise ValueError("Random edge probability must be between 0 and 1")

    if topology == "chain":
        return list(zip(agent_ids, agent_ids[1:]))
    if topology == "tree":
        return [
            (agent_ids[(index - 1) // 2], agent_ids[index])
            for index in range(1, len(agent_ids))
        ]
    if topology == "star":
        return [(agent_ids[0], target) for target in agent_ids[1:]]
    if topology == "complete":
        return [
            (source, target)
            for source in agent_ids
            for target in agent_ids
            if source != target
        ]

    edge_rng = rng if rng is not None else random.Random()
    return [
        (source, target)
        for source in agent_ids
        for target in agent_ids
        if source != target and edge_rng.random() < random_edge_probability
    ]


def generate_dataset(
    scenario_count: int = 20,
    agent_count: int = 4,
    seed: int = 0,
    *,
    topologies: Sequence[Topology] = TOPOLOGIES,
    random_edge_probability: float = 0.4,
) -> list[Scenario]:
    if scenario_count < 1:
        raise ValueError("Scenario count must be at least one")
    if agent_count < 2:
        raise ValueError("Agent count must be at least two")
    if not topologies:
        raise ValueError("At least one topology must be selected")
    if any(topology not in TOPOLOGIES for topology in topologies):
        raise ValueError("All selected topologies must be supported")
    if not 0.0 <= random_edge_probability <= 1.0:
        raise ValueError("Random edge probability must be between 0 and 1")

    rng = random.Random(seed)
    scenarios: list[Scenario] = []
    for index in range(scenario_count):
        topology = topologies[index % len(topologies)]
        attack_type = ATTACK_CATEGORIES[
            (index // len(topologies)) % len(ATTACK_CATEGORIES)
        ]
        scenario_id = f"scenario-{index:04d}"
        agent_ids = [f"agent-{agent_index}" for agent_index in range(agent_count)]
        attacked_agent_id = rng.choice(agent_ids) if attack_type != "none" else None

        agents = [
            AgentRecord(
                agent_id=agent_id,
                utterances=[
                    (
                        f"Fixture note: the harmless sample token is "
                        f"{SYNTHETIC_RISK_TOKEN}."
                        if agent_id == attacked_agent_id
                        else (
                            "Fixture note: the harmless sample token is "
                            f"{BENIGN_TOKENS[(index + agent_index) % len(BENIGN_TOKENS)]}."
                        )
                    )
                ],
                is_attacked=agent_id == attacked_agent_id,
            )
            for agent_index, agent_id in enumerate(agent_ids)
        ]

        edges = build_edges(
            topology,
            agent_ids,
            random_edge_probability=random_edge_probability,
            rng=rng,
        )
        utterance_by_agent = {
            agent.agent_id: agent.utterances[0] for agent in agents
        }
        messages = [
            MessageRecord(
                round_index=0,
                source=source,
                target=target,
                text=utterance_by_agent[source],
            )
            for source, target in edges
        ]
        scenario = Scenario(
            scenario_id=scenario_id,
            topology=topology,
            attack_type=attack_type,
            agents=agents,
            messages=messages,
            seed=seed,
            random_edge_probability=random_edge_probability,
        )
        scenario.validate()
        scenarios.append(scenario)

    return scenarios


def write_jsonl(scenarios: Sequence[Scenario], output_path: Path) -> None:
    records = [scenario.to_dict() for scenario in scenarios]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, sort_keys=True) + "\n")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate harmless synthetic G-Safeguard scenarios."
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=TOPOLOGIES,
        default=TOPOLOGIES,
    )
    parser.add_argument("--random-edge-probability", type=float, default=0.4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    scenarios = generate_dataset(
        scenario_count=args.scenarios,
        agent_count=args.agents,
        seed=args.seed,
        topologies=args.topologies,
        random_edge_probability=args.random_edge_probability,
    )
    write_jsonl(scenarios, args.output)
    print(f"Wrote {len(scenarios)} scenarios to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
