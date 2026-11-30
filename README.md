# G-Safeguard Learning Lab

A small, learning-first implementation of ideas from the G-Safeguard paper for
multi-agent systems. The current lab can generate harmless synthetic scenarios,
turn them into utterance graphs, run a basic edge-aware GNN, and test a toy
training loop.

> **Current limitation:** this is not yet a working detector for real
> conversations. The GNN needs numeric inputs, and the lab does not yet include
> a text encoder, a trained model checkpoint, an adapter to the orchestra, or a
> visualization.

## Requirements

- Python 3.12 or newer
- `pip`
- A supported PyTorch installation (installed by the project setup below)

No NVIDIA API key is needed to run the lab, generate examples, or run its tests.

## Set up

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

On Windows PowerShell, use:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

## Generate sample scenarios

```sh
.venv/bin/python -m gsafeguard_mine.data_generator \
  --output /tmp/gsafeguard-scenarios.jsonl \
  --scenarios 20 \
  --agents 4 \
  --seed 13
```

Expected terminal message:

```text
Wrote 20 scenarios to /tmp/gsafeguard-scenarios.jsonl
```

The output is JSON Lines: one scenario per line. Each record contains the
scenario ID, communication topology, fixture category, agents and their
utterances/labels, directed messages, round, and generation seed. To inspect
the first record, use:

```sh
head -n 1 /tmp/gsafeguard-scenarios.jsonl
```

These are deliberately simple, harmless fixtures. Their text patterns are
artificial and can reveal the labels; **do not use them to claim detection
accuracy or real-world security**.

## Run the tests

```sh
.venv/bin/python -m unittest discover -s gsafeguard_mine/tests -v
```

Expected summary:

```text
Ran 16 tests
OK
```

The tests cover scenario generation, directed utterance graphs, GNN input/output
behavior, and a toy training run where loss decreases. The generated scores are
not meaningful detections: the toy GNN test uses an untrained model, and the toy
training test only checks that optimization can update its weights.

## What the modules do

- `gsafeguard_mine/data_generator.py` — creates deterministic synthetic
  scenarios.
- `gsafeguard_mine/utterance_graph.py` — represents agents as nodes and
  sender-to-recipient message histories as directed edges.
- `gsafeguard_mine/edge_gnn.py` — scores nodes from numeric node and edge
  features.
- `gsafeguard_mine/train.py` — trains the basic model from numeric examples and
  labels. It is currently a Python function, not a standalone command.

The GNN does not convert raw text into numeric features yet. It also does not
save or load a trained model, decide a risk threshold, prune communication
edges, or draw a graph.

## Using the existing orchestra

The text-only explainer → critic → verifier orchestra is a separate program and
is **not connected** to this lab yet. Its safe run steps and the current
integration status are in [`ORCHESTRATOR_GUIDE.md`](ORCHESTRATOR_GUIDE.md).
Running the live orchestra requires the NVIDIA client packages and your own
`NVIDIA_API_KEY`; the key should stay in an environment variable or an
untracked local `.env` file.

## Paper and project notes

- Research paper: [`docs/2502.11127v1.pdf`](docs/2502.11127v1.pdf)
- Project notes: [`docs/Swarm Security.pdf`](docs/Swarm%20Security.pdf)
- Specification: [`SPEC.md`](SPEC.md)
- Glossary and learning notes: [`LEARNING.md`](LEARNING.md)
- Open paper details and implementation choices: [`ASSUMPTIONS.md`](ASSUMPTIONS.md)

Read `ASSUMPTIONS.md` before interpreting implementation details as paper
requirements. In particular, the first GNN architecture and synthetic data
protocol are basic choices for this learning project, not a claim to reproduce
the paper's exact implementation.
# G-safeguard
