# MegSafeguard Lab: project specification

## Purpose

Build a learning-first, paper-grounded implementation and evaluation of G-Safeguard, a defense layer for multi-agent systems (MAS). It detects risky agents from the communication graph and limits further spread by removing their outgoing communication links.

The current project directory is `cybergym/gsafeguard/`. Its G-Safeguard paper is [`docs/2502.11127v1.pdf`](docs/2502.11127v1.pdf), not the `docs/G-Safeguard.pdf` filename mentioned in `AGENTS.md`. [`docs/Swarm Security.pdf`](docs/Swarm%20Security.pdf) contains project notes and learning context; treat the research paper as the source for claims about the method.

## Scope and guardrails

- Explain each module in plain language before implementing it. Do not quiz the learner; pause for their direction between milestones, as requested in [`AGENTS.md`](../AGENTS.md).
- Do not write implementation code until the learner has completed the first learning checkpoint and explicitly moves on.
- Ground the reimplementation in the paper. Do not fetch or inspect the paper's official repository unless the learner says “compare now.”
- Record every unresolved choice in [`ASSUMPTIONS.md`](ASSUMPTIONS.md); do not quietly turn unspecified details into “paper facts.”
- Work one milestone at a time, with a focused test and a results checkpoint for each.
- Keep any future demonstrations defensive and controlled. Use harmless, synthetic communication examples; do not generate or run exploit payloads. Model-generated code must not run outside a sandbox/container.
- For the learner's existing `recon → hypothesis → exec → verify` MAS, first inspect its actual interfaces before proposing an adapter. Any future integration is limited to defensive monitoring and controlled evaluation.
- Use NVIDIA Build for any future LLM calls, with credentials supplied through environment variables.

## Paper-backed system outline

At the end of each MAS dialogue round:

1. **Construct an utterance graph.** Agents are nodes. Directed communication links represent which agent sent a message to which recipient. Node representations embed an agent's current and historical utterances; edge representations summarize the history of messages on that link.
2. **Detect risky agents.** An edge-featured GNN propagates neighbor information, using both the neighbor's representation and the communication-edge representation. A node classifier produces an attack-risk probability for each agent.
3. **Intervene on communication.** For agents selected as high-risk, remove their outgoing links for the next round, limiting further spread. This does not undo messages already delivered or guarantee that the agent was never compromised.

The paper formalizes these components in Sections 3.1–3.4 and Equations 7–12. It uses cross-entropy over agent attack labels for training. The exact choices not specified by the paper are tracked in [`ASSUMPTIONS.md`](ASSUMPTIONS.md).

## Planned project layout

```text
gsafeguard/
├── AGENTS.md              # inherited project rules: ../AGENTS.md
├── docs/                  # supplied PDFs and later paper notes
├── my_pipeline/           # defensive adapter for the existing agent workflow
├── gsafeguard_mine/       # paper-grounded implementation, after learning gates
├── SPEC.md
├── ORCHESTRATOR_GUIDE.md # safe run instructions and current results
├── LEARNING.md            # glossary, lessons, and why log
├── ASSUMPTIONS.md         # paper ambiguities and project decisions
└── .agents/               # existing skills; optional workflows may be added later
```

The existing directory is kept in place rather than renamed or duplicating the PDFs. `my_pipeline/` currently contains orientation notes; `gsafeguard_mine/` contains the data generator, utterance-graph builder, and basic edge-aware GNN.

## Milestones

Follow the sequence in `AGENTS.md`, with a learning checkpoint before milestone 1:

0. **Learn the foundations:** GNN, message passing, and node classification; answer the checkpoint questions before implementation.
1. **Data generator:** create deterministic, harmless synthetic communication scenarios with labeled agents and directed links; verify schema, topology, and label consistency.
2. **Utterance graph:** group raw agent utterances into nodes and directed message histories into edges; test history preservation and direction on small hand-checkable examples. Embeddings are a later step.
3. **Edge-featured GNN:** implement a basic one-layer edge-aware scorer; test output shapes, edge-feature use, and nodes with no incoming edges.
4. **Training:** train the classifier with per-agent cross-entropy; the current basic trainer is a learning demo, not a validated experiment.
5. **Edge pruning:** remove only flagged agents' outgoing links for the next round; test directionality and preservation of unrelated links.
6. **Evaluation harness:** measure detection and system-level outcomes on controlled cases.
7. **Compare to the official repository:** only after the learner says “compare now.”
8. **Improvements:** propose and test changes separately from the paper-faithful baseline.

Each milestone must be explained before its module is written, tested before moving on, and followed by a plain-language results summary. Do not add quizzes.

## Evaluation and completion criteria

- The graph encodes agent identity, utterance history, message direction, and edge-message history without leaking evaluation labels into features.
- Per-agent risk scores and predicted labels have a documented, tested mapping to ground-truth labels.
- Pruning affects only outgoing links of selected agents and only the subsequent communication round.
- Report node-level detection measures (including precision, recall, and F1), attacker-recognition accuracy where applicable, and system-level outcomes.
- When using the paper's ASR metric, use its definition: the proportion of agents exhibiting malicious or incorrect behavior. Do not silently substitute a different, more common ASR definition.
- Report utility/answer quality alongside safety outcomes so apparent security gains do not hide a collapsed or unusable MAS.
- State dataset construction, splits, seeds, thresholds, and all deviations from the paper.
- Never describe the paper's transfer results as a guarantee for a new topology or workflow.

## Initial teaching plan

Start with the three requested ideas in [`LEARNING.md`](LEARNING.md):

1. **GNN:** a neural network that learns from entities and their relationships.
2. **Message passing:** the repeated exchange and combination of information between connected graph nodes.
3. **Node classification:** assigning a label or risk score to each graph node.

The first lesson is documented in [`LEARNING.md`](LEARNING.md). Explain later topics in plain language as they arise; do not quiz the learner.
