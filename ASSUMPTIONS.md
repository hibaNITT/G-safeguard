# Assumptions and open questions

This file separates paper statements from decisions needed to build a reproducible project. “Open” means no implementation choice has been made. When resolved, record the choice, rationale, and evidence here rather than rewriting it as though the paper specified it.

## Open implementation decisions

| ID | Question or gap | Why it matters | Status |
|---|---|---|---|
| A1 | Which text encoder and version should be used? Section 3.1 gives MiniLM as an example; the experiment setup says it uses SentenceBERT. | Node and edge embeddings affect learned behavior and comparability. | Open |
| A2 | What exact permutation-invariant edge-history fusion function `F` should be implemented? | Equation 8 requires a learnable permutation-invariant function but does not define its architecture. | Open |
| A3 | What GNN architecture, layer count, edge transform `ψ`, aggregation `AGGR`, and node update `COMB` should be used? | Equation 9 defines the roles of these functions, not a complete layer configuration. | Resolved for the basic baseline: one edge-aware layer transforms `[source node, edge]`, mean-aggregates incoming messages at the target, concatenates with the target state, then applies a linear layer and ReLU. This is a simple starting point, not a paper-specified architecture. |
| A4 | What optimizer, learning rate, batch size, epoch count, regularization, and checkpoint rule should training use? | These choices affect reproducibility and detection quality. | Resolved for the basic training demonstration: Adam, learning rate 0.01, 50 epochs, and all supplied graphs in one update per epoch. No validation split or checkpointing yet; these defaults are for learning the training flow only. |
| A5 | What risk-score threshold or selection rule converts probabilities into the risky set `Ṽ_atk`? | The paper defines scores and pruning of identified nodes, but the decision cutoff is not specified in the main method. | Open |
| A6 | How exactly are training labels assigned when information has propagated to agents that were not initial attackers? | The paper distinguishes attacked agents and discusses infectious agents, but the operational labeling protocol needs to be made explicit. | Partially resolved for milestone 1: label only the seeded source; propagation labels remain open. |
| A7 | What are the graph's self-loop policy, duplicate-message policy, history window, and handling of changing or missing edges? | These affect message passing and the meaning of historical node/edge representations. | Partially resolved: generated links have no self-links; graph construction groups repeated messages by directed pair and preserves their round order. Full multi-round inputs remain open. |
| A8 | What exact train/validation/test split, random seeds, class balancing, and leakage controls reproduce the experiments? | The paper describes dataset construction (including randomly selected samples) but additional reproducibility details are required for an implementation. | Open |
| A9 | How should the existing `recon → hypothesis → exec → verify` workflow map to agents, utterances, rounds, and directed communication edges? | The paper's method assumes a graph-like MAS; the actual project interfaces and shared-state flow have not been inspected. | Open |
| A10 | Which safe, controlled datasets and fixtures can support the first implementation? | Tests need known labels without using harmful payloads or untrusted execution. | Resolved for milestone 1: use generated, harmless synthetic utterances and explicit source-agent labels; this is not a paper-reproduction dataset. |
| A11 | What topology mix, graph density, and scenario balance should the first generator use? | These choices affect reproducibility and how examples are distributed. | Resolved for milestone 1: cycle through chain, tree, star, random, and complete topologies; use 0.4 edge probability for random graphs; cycle through no-attack and three labeled fixture categories. |
| A12 | Should fixture category metadata be part of model input? | Including it could leak the scenario label and produce misleading evaluation. | Resolved: category is dataset metadata only and must not become a node or edge feature. |
| A13 | Can the synthetic fixtures support claims about real-world detection quality? | Their intentionally simple harmless text patterns are not representative of the paper's datasets or real attack behavior. | Resolved: no. Use them only to verify schemas and graph/label mechanics; do not use their scores as evidence of model effectiveness. |
| A14 | What order should be used when grouping multiple messages on one edge? | Equation 8 consumes message histories, while the paper does not define a storage order. | Resolved for graph construction: order by round; preserve input order for messages in the same round. The later fusion function must satisfy the paper's permutation-invariance requirement. |
| A15 | What input vectors does the first GNN implementation consume? | The graph milestone deliberately preserves raw text and no text encoder has been selected. | Resolved for milestone 3: accept caller-supplied, finite numeric node and edge vectors of a shared dimension, matching the paper's `D`; defer text embedding to a later milestone. |
| A16 | Which computational framework should implement trainable GNN layers? | No ML framework was preinstalled, and the next training milestone needs automatic differentiation. | Resolved: use PyTorch (`torch>=2.15,<3`) and declare it in this lab's `pyproject.toml`; test on CPU. |
| A17 | What data should verify the first training loop? | The current text fixtures have trivial label-correlated markers and are not valid evidence of detection performance. | Resolved: test with a tiny hand-built numeric graph and known labels; use only to verify loss calculation and weight updates. |

## Definitions that must not be conflated

- **Paper-specific ASR:** The paper defines ASR as the proportion of agents that exhibit malicious or incorrect behavior. Record this definition whenever reporting a reproduction.
- **Attack labels versus detection scores:** Labels are training/evaluation targets; scores are model outputs. The score-to-intervention rule is an open choice (A5).
- **Attacked versus infectious:** An initially compromised agent and a later agent that repeats or forwards misleading content may not be the same label category. Resolve this before generating labels (A6).
- **Detection versus remediation:** Identifying a risky node does not undo messages already sent. The paper's described remediation removes outgoing links for the next round.
- **Transferability versus guarantee:** The paper reports experiments transferring across tested system sizes/configurations. It does not prove that the method will work for every MAS or topology.

## Paper-grounded facts

- The method constructs an utterance graph with agent utterance histories as node representations and communication histories as edge representations (Equations 7–8).
- The detector is an edge-aware, multi-layer GNN followed by a sigmoid node-risk classifier (Equations 9–10).
- The training objective is cross-entropy on agent attack labels (Equation 12).
- The described intervention removes outgoing edges of selected high-risk agents from the next round's topology (Equation 11).
- The paper acknowledges that detection/remediation is not preemptive: some agents may already be compromised before detection.
- The paper describes dataset construction from attack scenarios and MAS structures in Section 4.1, but does not define the complete data-generation protocol used by this first controlled fixture generator.

## Milestone 1 decisions

- Each generated scenario has one dialogue round, a configurable number of agents, directed message records, and explicit per-agent `is_attacked` labels.
- No-attack scenarios have no positive labels. Each synthetic attack-category scenario has exactly one positive label, representing the seeded source only. The generator does not simulate propagation or claim downstream agents are benign after receiving a message.
- Fixture text uses harmless test claims; attack-category names are labels only and do not trigger realistic prompt, memory, or tool attack behavior.
- The supported topologies are chain, binary tree, outward star, random directed graph, and complete directed graph. A random graph independently samples each possible non-self directed edge with probability 0.4 by default.
- Dataset generation is deterministic for a fixed seed; each record includes the seed and random-edge probability. JSON Lines is used so each scenario is an independently readable record.
- The fixture text is intentionally simple and can correlate strongly with labels. Use these examples only to test data plumbing, not to train or claim effective attack detection.

## Milestone 2 decisions

- The graph builder preserves agent utterances and message text as raw histories; it does not select or run an embedding model.
- One node is created per agent. Messages are grouped by ordered `(source, target)` pair, so the reverse direction is a separate edge. Node attack labels stay available as targets and are not mixed into utterance text.
- Current fixtures contain one round. The graph format retains message round indexes so later multi-round histories can be represented, but extending the scenario input format to multiple rounds remains open.

## Milestone 3 decisions

- The GNN consumes numeric vectors supplied by the caller; this milestone does not embed raw utterances or message histories.
- The initial model has one edge-aware layer. Each directed edge sends a transformed source-node/edge-feature vector to its target; incoming vectors are mean-aggregated.
- The layer concatenates each target's current features with its aggregate, then applies a linear update and ReLU. A linear node head returns logits; `predict_proba` applies sigmoid for Equation 10 risk probabilities.
- Empty-edge graphs produce zero neighbor aggregates, leaving each node's self representation available to the update.
- These architecture details fill in Equation 9's unspecified functions for a basic baseline; they are not claimed to be the paper's exact implementation.

## Milestone 4 decisions

- The trainer uses binary cross-entropy with logits, matching the paper's per-agent cross-entropy objective in Equation 12.
- It uses Adam and updates from all provided graphs once per epoch. Defaults are 50 epochs and learning rate 0.01; they are starter settings, not paper-specified hyperparameters.
- The test uses a small hand-built numeric graph to verify that the loss can decrease. It does not evaluate detection quality, text encoding, or real multi-agent conversations.

These are source-paper claims, not guarantees about a new implementation. The supporting source is `docs/2502.11127v1.pdf`, especially Sections 3–4 and the limitation section.
