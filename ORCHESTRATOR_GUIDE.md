# Running the orchestra and G-Safeguard

## Important: these are not connected yet

Your text-only orchestra and G-Safeguard are currently separate programs:

- [`../multiagent/stage4.py`](../multiagent/stage4.py) runs the explainer → critic → verifier loop and prints its progress and findings.
- [`gsafeguard_mine/`](./gsafeguard_mine/) contains a graph builder, a small GNN, and a toy trainer. It does not yet read the orchestra's state, score its messages, or create a visualization.

The GNN expects numeric node and edge features. The orchestra currently keeps outputs in `TaskState.findings` as text, so an adapter, a text encoder, and a trained model checkpoint are still needed before the GNN can score actual orchestra conversations.

It is possible to connect them. The current text-only loop has three agents and two handoffs per turn, so the communication structure is understandable. What is missing is a structured handoff log, conversion of text into numeric features, and a trained detector. The available NVIDIA key and API packages were not present when this guide was prepared, so a live orchestra run was not attempted.

## Run the text-only orchestra

This runs the existing benign example in `stage4.py` (“Explain what a race condition is”). It makes NVIDIA Build API calls, so use an environment that already has the required `openai` and `python-dotenv` packages and an `NVIDIA_API_KEY` environment variable or a local `.env` file. Do not put the key in source code or commit it.

From a terminal:

```sh
cd /Users/hibaf/projects/cybergym/multiagent
python3 stage4.py
```

The script prints each turn, whether the verifier marked it verified, and a final summary of the findings. It may make up to nine model requests (three agents per turn, up to three turns). The exact text and number of turns depend on the model response. This script currently produces terminal output, not a graph or chart.

## Run the current G-Safeguard checks

From a separate terminal:

```sh
cd /Users/hibaf/projects/cybergym/gsafeguard
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest discover -s gsafeguard_mine/tests -v
```

This runs the generator, graph, GNN, and training tests. It does not call NVIDIA Build or run the orchestra.

## Latest verified result

| Check | Result |
|---|---|
| G-Safeguard unit tests | 16 passed |
| Toy training check | Loss decreased on a small, hand-built numeric graph |
| Synthetic-agent graph-to-GNN smoke test | 4 nodes and 3 directed edges produced 4 finite scores |
| Orchestra run during this work | Not run |
| G-Safeguard scores on orchestra messages | Not available; there is no integration, text encoder, or trained checkpoint yet |
| Visual output | None yet |

The synthetic-agent smoke test uses fixed numeric inputs and an untrained model. It only checks that generated agents can be turned into a graph and passed through the GNN; its scores are not detection results. The toy training result only checks that the training loop can update model weights.

## How an eventual safe visual test will work

The next integration should use the benign text-only orchestra first:

1. Record each handoff with the turn, sender, recipient, and message text. In the current loop, the natural handoffs are explainer → critic and critic → verifier.
2. Convert message and agent text into numeric features. The paper names MiniLM and SentenceBERT in different places, so the encoder choice must be recorded before using it.
3. Train and save a model on suitable labeled data, then score each agent after a dialogue round.
4. Draw agents as circles and handoffs as arrows; color or label nodes with the model scores.

Until those pieces exist, a picture would show only the communication structure—not a valid G-Safeguard detection result. Keep the first visualization on harmless mock or text-only conversations. Do not run the separate CyberGym proof-of-concept execution path as part of this demo.
