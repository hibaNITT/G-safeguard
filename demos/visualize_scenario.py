from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Collection

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from gsafeguard_mine.data_generator import TOPOLOGIES, Scenario, generate_dataset
from gsafeguard_mine.utterance_graph import UtteranceGraph, build_utterance_graph


def remove_flagged_outgoing_edges(
    graph: UtteranceGraph,
    flagged_agent_ids: Collection[str],
) -> UtteranceGraph:
    flagged = set(flagged_agent_ids)
    known_agents = {node.agent_id for node in graph.nodes}
    unknown_agents = flagged - known_agents
    if unknown_agents:
        raise ValueError(f"Unknown flagged agent IDs: {sorted(unknown_agents)}")

    pruned_graph = replace(
        graph,
        edges=tuple(
            edge for edge in graph.edges if edge.source not in flagged
        ),
    )
    pruned_graph.validate()
    return pruned_graph


def _to_networkx(graph: UtteranceGraph) -> nx.DiGraph:
    directed_graph = nx.DiGraph()
    directed_graph.add_nodes_from(
        (node.agent_id, {"is_attacked": node.is_attacked}) for node in graph.nodes
    )
    directed_graph.add_edges_from(
        (edge.source, edge.target) for edge in graph.edges
    )
    return directed_graph


def _draw_graph(
    axis: Axes,
    graph: UtteranceGraph,
    positions: dict[str, object],
    title: str,
) -> None:
    directed_graph = _to_networkx(graph)
    colors = [
        "red" if directed_graph.nodes[node]["is_attacked"] else "lightgrey"
        for node in directed_graph.nodes
    ]
    nx.draw_networkx(
        directed_graph,
        pos=positions,
        ax=axis,
        node_color=colors,
        node_size=1400,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=18,
        with_labels=True,
        font_size=9,
    )
    axis.set_title(title)
    axis.axis("off")


def draw_scenario(scenario: Scenario, output: Path | None = None) -> None:
    graph = build_utterance_graph(scenario)
    flagged_agent_ids = {node.agent_id for node in graph.nodes if node.is_attacked}
    pruned_graph = remove_flagged_outgoing_edges(graph, flagged_agent_ids)
    network_graph = _to_networkx(graph)
    positions = nx.spring_layout(network_graph, seed=13)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    _draw_graph(
        axes[0],
        graph,
        positions,
        f"Original graph\nTopology: {scenario.topology} | Fixture: {scenario.attack_type}",
    )
    _draw_graph(
        axes[1],
        pruned_graph,
        positions,
        "Illustration only — ground-truth labels, not detection\n"
        f"Outgoing links removed | Topology: {scenario.topology} | "
        f"Fixture: {scenario.attack_type}",
    )
    figure.legend(
        handles=[
            Patch(facecolor="red", label="Ground-truth attacked agent"),
            Patch(facecolor="lightgrey", label="Other agents"),
        ],
        loc="lower center",
        ncol=2,
    )
    figure.tight_layout(rect=(0, 0.1, 1, 1))

    if output is not None:
        figure.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved graph illustration to {output}")
    else:
        plt.show()
    plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw a synthetic G-Safeguard graph and pruning illustration."
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--topology", choices=TOPOLOGIES, default="complete")
    default_output = (
        Path(__file__).resolve().parents[1]
        / "gsafeguard_mine"
        / "tests"
        / "graph-pruning-demo.png"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"Image output path (default: {default_output})",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    scenarios = generate_dataset(
        scenario_count=2,
        agent_count=4,
        seed=args.seed,
        topologies=(args.topology,),
    )
    scenario: Scenario = next(
        item for item in scenarios if any(agent.is_attacked for agent in item.agents)
    )
    draw_scenario(scenario, args.output)


if __name__ == "__main__":
    main()
