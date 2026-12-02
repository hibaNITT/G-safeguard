# G-Safeguard Learning Lab

G-Safeguard is a defensive learning project inspired by a research paper on
detecting risky agents in multi-agent systems (MAS). This repository is
**not** a ready-to-use security product. It currently provides a small,
controlled lab for learning how agent data becomes a graph, how a graph neural
network (GNN) produces node scores, and how a basic PyTorch training loop
updates model weights.

The lab is safe to run on a personal computer: it uses only synthetic text,
hand-built or generated graphs, and CPU-based PyTorch. It does not need an
NVIDIA API key, and it does not execute agent-generated code.

## What you can run

At this stage, you can:

- Generate harmless, labeled synthetic scenarios.
- Convert a scenario into a directed utterance graph.
- Pass numeric node and edge features through a one-layer edge-aware GNN.
- Run a toy training example that adjusts the model's weights.
- Run 16 unit tests that check the data, graph, model, and training plumbing.

You should **not** expect:

- A working detector for real prompt injection or harmful conversations.
- Text-to-vector embedding. The current GNN accepts numeric vectors only.
- Integration with a real MAS or this project's example pipeline.
- A saved or downloadable trained model.
- A probability threshold, edge-pruning behavior, or graph visualization.
- Evidence that the synthetic examples detect attacks with real-world accuracy.

The generated text and labels are deliberately simple. They verify the
software's data structures and mechanics; they are not a realistic benchmark.

## Conceptual overview

G-Safeguard divides monitoring into two ideas:

1. **Represent the conversation as a graph.** An agent is a node. A directed
   message from one agent to another is an edge. Each node keeps its utterance
   history, and each edge keeps its sender-to-recipient message history.
2. **Score each agent in context.** A GNN combines a node's numeric
   representation with representations of its incoming neighbors and the
   connecting edges. A final node classifier produces one risk value per agent.

The intended defense would later use those values to remove the outgoing links
of sufficiently risky agents, slowing contamination of the rest of the MAS.
That decision rule, text encoder, trained model, and pruning implementation
are not complete in this repository.

For the definitions and paper-grounded notes, see [LEARNING.md](LEARNING.md).
The paper is in [docs/2502.11127v1.pdf](docs/2502.11127v1.pdf). Where the paper
leaves implementation choices open, the project records the choices in
[ASSUMPTIONS.md](ASSUMPTIONS.md).

## Requirements

- Git
- Python 3.12 or newer
- `pip`
- PyTorch, installed automatically with the project
- About 1 GB of free disk space is reasonable for Python and PyTorch
- A supported CPU or GPU is optional; the documented tests run on CPU

No NVIDIA account or API key is used by the local lab.

Check your versions:

```text
git --version
python3 --version
```

On Windows, `python --version` or `py -3 --version` is used instead of
`python3 --version`.

## Get the project from GitHub

Clone the repository:

```sh
git clone https://github.com/hibaNITT/G-safeguard.git
cd G-safeguard
```

If GitHub prompts you to authenticate, use your normal GitHub sign-in or a
configured SSH key. For the HTTPS clone command above, you do not need an API
key.

## Set up a local environment

The project uses an isolated virtual environment so its Python packages do not
change packages used by other projects.

### macOS or Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
```

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

The editable install means changes to the source files are used immediately.
The setup adds only the PyTorch dependency declared in
[pyproject.toml](pyproject.toml).

## Run the example scenario generator

From the repository root:

### macOS or Linux

```sh
.venv/bin/python -m gsafeguard_mine.data_generator \
  --output /tmp/gsafeguard-scenarios.jsonl \
  --scenarios 20 \
  --agents 4 \
  --seed 13
```

### Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m gsafeguard_mine.data_generator `
  --output $env:TEMP\gsafeguard-scenarios.jsonl `
  --scenarios 20 `
  --agents 4 `
  --seed 13
```

You should see:

```text
Wrote 20 scenarios to <your output path>
```

For the macOS/Linux command, inspect the first scenario with:

```sh
head -n 1 /tmp/gsafeguard-scenarios.jsonl
```

For PowerShell:

```powershell
Get-Content "$env:TEMP\gsafeguard-scenarios.jsonl" -First 1
```

Each JSONL line is a separate scenario containing:

- A scenario ID and random seed.
- A topology: `chain`, `tree`, `star`, `random`, or `complete`.
- An attack fixture category or `none`.
- One agent with `is_attacked: true` in a synthetic attack scenario.
- Directed messages with source, target, text, and round number.

The same command and seed produce the same generated scenarios. This makes
sample runs easy to repeat, but does not make the fixtures realistic.

Useful generator options:

```text
--scenarios 20                Number of scenarios to generate
--agents 4                    Agents in each scenario
--seed 13                     Reproducible random seed
--topologies chain star       Restrict the topology set
--random-edge-probability 0.4 Probability used for random directed edges
--output path.jsonl           Required JSON Lines output path
```

## Run the tests

From the repository root:

### macOS or Linux

```sh
.venv/bin/python -m unittest discover -s gsafeguard_mine/tests -v
```

### Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s gsafeguard_mine/tests -v
```

The expected summary is:

```text
Ran 16 tests

OK
```

The tests cover:

- Repeated and individually generated scenario consistency.
- Directed, grouped utterance graphs.
- GNN input shape and invalid-input checks.
- A smoke test passing synthetic agents through the GNN.
- A toy training loop that decreases loss over 50 epochs.

Some PyTorch environments may print a NumPy initialization warning. That
warning is from PyTorch not finding NumPy and does not prevent these tests
from running; NumPy is not required by the project.

## Draw the graph and pruning illustration

The optional visualization demo uses Matplotlib and NetworkX, included in the
project dependencies. Run it from the repository root:

```sh
.venv/bin/python -m demos.visualize_scenario
```

The demo generates a deterministic synthetic scenario, builds its utterance
graph, and draws the original and a second graph with the ground-truth attacked
agent's outgoing edges removed. The second graph is explicitly an
illustration—not a detector result—and does not run model inference. By
default, it saves `gsafeguard_mine/tests/graph-pruning-demo.png`; use
`--output` to choose another path, `--topology` to choose `chain`, `tree`,
`star`, `random`, or `complete`, or `--seed` to change the generated example.

## How the code fits together

| Module | Purpose |
|---|---|
| [gsafeguard_mine/data_generator.py](gsafeguard_mine/data_generator.py) | Creates deterministic, harmless scenarios and JSONL output. |
| [gsafeguard_mine/utterance_graph.py](gsafeguard_mine/utterance_graph.py) | Converts agents and directed messages into raw-text graph nodes and edges. |
| [gsafeguard_mine/edge_gnn.py](gsafeguard_mine/edge_gnn.py) | Provides the small edge-aware PyTorch GNN and sigmoid probability method. |
| [gsafeguard_mine/train.py](gsafeguard_mine/train.py) | Demonstrates binary cross-entropy training on supplied numeric graph examples. |
| [gsafeguard_mine/tests/](gsafeguard_mine/tests/) | Validates schemas, graph behavior, GNN behavior, and toy training. |

The GNN currently requires finite numeric tensors of the same feature
dimension:

- `node_features`: `[number of agents, feature dimension]`
- `edge_index`: `[2, number of edges]`, containing source and target positions
- `edge_features`: `[number of edges, feature dimension]`
- Output: one logit per agent, or one sigmoid probability per agent through
  `predict_proba(...)`

The implementation does not convert words or sentences to these vectors.
Text embedding is therefore the next conceptual step before real messages can
be scored.

## What the project does and does not prove

The positive scenario label identifies the seeded source agent. It does not
automatically label every recipient as an attacked or infectious agent. Agent
propagation and the distinction between initially attacked, infected, and
benign agents remain open design questions.

The toy test proves only that the training function can calculate loss, run
PyTorch backpropagation, update weights, and reduce loss on a hand-built
example. It does not prove detection quality.

The synthetic smoke test proves only that the graph and GNN shapes and
edge-direction handling work. Its generated probabilities are untrained
scores, not findings about a real system.

The project therefore should be described as a **learning implementation**,
not as a reproduction of the paper's complete experiments.

## Existing MAS/orchestra status

This repository has two separate areas:

- [gsafeguard_mine/](gsafeguard_mine/) contains the graph and GNN learning lab.
- [my_pipeline/](my_pipeline/) contains integration notes for a future
  defensive adapter.

They are not connected to a live multi-agent workflow. The existing text-only
orchestra is documented separately in
[ORCHESTRATOR_GUIDE.md](ORCHESTRATOR_GUIDE.md).

Running a live orchestra would require additional packages and an
`NVIDIA_API_KEY`; it is optional and is not needed for the G-Safeguard lab
commands above. Never commit an API key. Supply it through an environment
variable or an untracked local `.env` file.

## Troubleshooting

### `python3` or `py` is not found

Install Python 3.12 or newer and reopen the terminal. Make sure the Python
launcher is on `PATH`. Verify the installation with `python3 --version` or
`py -3 --version`.

### `No module named gsafeguard_mine`

Run the command from the repository root and confirm the editable install:

```sh
.venv/bin/python -m pip install -e .
```

On Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

### PyTorch installation fails

Update `pip`, confirm that your Python version is supported, and retry the
editable install. On Apple silicon, PyTorch CPU support is normally sufficient
for this lab.

### The tests fail after changing code

Run the focused module first to reduce diagnostic noise. For example:

```sh
.venv/bin/python -m unittest gsafeguard_mine.tests.test_edge_gnn -v
```

Replace `test_edge_gnn` with the relevant test module name.

## Project documentation

- [LEARNING.md](LEARNING.md): plain-language GNN concepts and glossary.
- [SPEC.md](SPEC.md): project scope, milestones, and completion criteria.
- [ASSUMPTIONS.md](ASSUMPTIONS.md): paper gaps and explicit implementation
  decisions.
- [ORCHESTRATOR_GUIDE.md](ORCHESTRATOR_GUIDE.md): safe notes on the separate
  text-only orchestra.
- [gsafeguard_mine/README.md](gsafeguard_mine/README.md): concise module-level
  overview.
- [docs/2502.11127v1.pdf](docs/2502.11127v1.pdf): the supplied G-Safeguard
  research paper.
- [docs/Swarm Security.pdf](docs/Swarm%20Security.pdf): supplied project and
  swarm-security notes.
