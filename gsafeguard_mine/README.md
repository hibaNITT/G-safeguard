# G-Safeguard reimplementation

`data_generator.py` creates labeled, harmless synthetic communication scenarios. `utterance_graph.py` organizes them into raw-text agent nodes and directed message-history edges. `edge_gnn.py` provides a small, one-layer edge-aware node scorer. `train.py` adjusts that scorer from numeric examples and labels.

The generated risk examples are controlled fixtures, not realistic attack payloads. See `../ASSUMPTIONS.md` for decisions made because the paper does not fully specify the data-generation protocol.

For how to run the existing text-only orchestra and the current G-Safeguard checks, see [`../ORCHESTRATOR_GUIDE.md`](../ORCHESTRATOR_GUIDE.md).

Set up the lab environment and run the focused tests from the lab root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest discover -s gsafeguard_mine/tests -v
```

The JSON Lines output stores one scenario per line, including topology, messages, labels, seed, and random-edge probability.

The GNN and trainer expect numeric node and edge vectors of the same dimension. Text embedding, meaningful evaluation, and connecting to an MAS are later steps; the encoder choice is still open because the paper names more than one candidate. The toy training test only checks that optimization runs and loss decreases.
