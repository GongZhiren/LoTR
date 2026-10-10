# News

## 2026-10 — public release

- Reference implementation of the full LoTR pipeline: token-level sentence
  readouts, logic-state basis, layer-wise state probes, gradient-fitted pathway
  templates, and causal sentence-level routing.
- The eight outer reasoning paradigms (Vanilla, Chain-of-Thought,
  Plan-and-Solve, Self-Refine, Self-Consistency, Best-of-N, Constrained Beam,
  Mini-MCTS) with the paper's decoding budgets, for both the Identity and LoTR
  arms.
- Benchmark-native scorers for the ten evaluation benchmarks, including
  execution-based HumanEval pass@1.
- The three compiled K = 6 artifacts used in the paper (Llama-3.1-8B,
  Qwen2.5-14B, Mixtral-8×7B) with a checksum manifest.
- CPU tests of the method contract, prompts, scorers, paradigm control flow, and
  released artifacts; continuous integration.
