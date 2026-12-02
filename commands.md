# dependencies
cd /Users/hibaf/projects/gsafeguard
python3 -m venv .venv
.venv/bin/python -m pip install -e .

# Generate the sample scenarios
.venv/bin/python -m gsafeguard_mine.data_generator \
  --output /tmp/gsafeguard-demo.jsonl \
  --scenarios 20 \
  --agents 4 \
  --seed 13

#  Show one scenario and its label
sed -n '6p' /tmp/gsafeguard-demo.jsonl | python3 -m json.tool

# Turn the scenario into a graph

.venv/bin/python - <<'PY'
from gsafeguard_mine.data_generator import generate_dataset
from gsafeguard_mine.utterance_graph import build_utterance_graph

scenario = generate_dataset(scenario_count=20, seed=13)[5]
graph = build_utterance_graph(scenario)

print(f"Scenario: {graph.scenario_id}, round: {graph.round_index}")
for node in graph.nodes:
    print("NODE:", node.agent_id, "attacked:", node.is_attacked)
    print("  utterances:", node.utterance_history)
for edge in graph.edges:
    print("EDGE:", edge.source, "->", edge.target)
    print("  messages:", edge.message_history)
PY

#  Run the tests
.venv/bin/python -m unittest discover -s gsafeguard_mine/tests -v

# visualize

.venv/bin/python -m demos.visualize_scenario