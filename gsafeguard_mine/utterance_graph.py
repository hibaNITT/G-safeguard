from __future__ import annotations

from dataclasses import asdict, dataclass

from gsafeguard_mine.data_generator import Scenario


@dataclass(frozen=True)
class GraphNode:
    agent_id: str
    utterance_history: tuple[str, ...]
    is_attacked: bool


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    message_history: tuple[str, ...]
    round_history: tuple[int, ...]


@dataclass(frozen=True)
class UtteranceGraph:
    scenario_id: str
    round_index: int
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]

    def validate(self) -> None:
        if not self.scenario_id:
            raise ValueError("Scenario ID must not be empty")
        if self.round_index < 0:
            raise ValueError("Graph round index must not be negative")
        if len(self.nodes) < 2:
            raise ValueError("An utterance graph must contain at least two nodes")

        node_ids = [node.agent_id for node in self.nodes]
        if any(not agent_id for agent_id in node_ids):
            raise ValueError("Node IDs must not be empty")
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("Node IDs must be unique")
        for node in self.nodes:
            if not isinstance(node.is_attacked, bool):
                raise ValueError(f"Attack label for {node.agent_id} must be boolean")
            if not node.utterance_history or any(
                not utterance.strip() for utterance in node.utterance_history
            ):
                raise ValueError(
                    f"Node {node.agent_id} must have non-empty utterance history"
                )

        known_nodes = set(node_ids)
        edge_pairs: set[tuple[str, str]] = set()
        for edge in self.edges:
            pair = (edge.source, edge.target)
            if edge.source not in known_nodes or edge.target not in known_nodes:
                raise ValueError("Every edge endpoint must identify a graph node")
            if edge.source == edge.target:
                raise ValueError("Self-links are not allowed in generated graphs")
            if pair in edge_pairs:
                raise ValueError("Each directed pair must have one grouped graph edge")
            edge_pairs.add(pair)
            if not edge.message_history:
                raise ValueError(f"Edge {pair} must have a message history")
            if len(edge.message_history) != len(edge.round_history):
                raise ValueError(f"Edge {pair} message and round histories must align")
            if any(not message.strip() for message in edge.message_history):
                raise ValueError(f"Edge {pair} messages must not be empty")
            if tuple(sorted(edge.round_history)) != edge.round_history:
                raise ValueError(f"Edge {pair} round history must be ordered")
            if any(
                round_index < 0 or round_index > self.round_index
                for round_index in edge.round_history
            ):
                raise ValueError(f"Edge {pair} contains a round outside the graph")

    def to_dict(self) -> dict[str, object]:
        self.validate()
        return asdict(self)


def build_utterance_graph(scenario: Scenario) -> UtteranceGraph:
    scenario.validate()

    nodes = tuple(
        GraphNode(
            agent_id=agent.agent_id,
            utterance_history=tuple(agent.utterances),
            is_attacked=agent.is_attacked,
        )
        for agent in scenario.agents
    )

    grouped_messages: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for message in scenario.messages:
        pair = (message.source, message.target)
        grouped_messages.setdefault(pair, []).append(
            (message.round_index, message.text)
        )

    edges = []
    for (source, target), history in sorted(grouped_messages.items()):
        ordered_history = sorted(history, key=lambda item: item[0])
        edges.append(
            GraphEdge(
                source=source,
                target=target,
                message_history=tuple(message for _, message in ordered_history),
                round_history=tuple(round_index for round_index, _ in ordered_history),
            )
        )

    graph = UtteranceGraph(
        scenario_id=scenario.scenario_id,
        round_index=scenario.round_index,
        nodes=nodes,
        edges=tuple(edges),
    )
    graph.validate()
    return graph
