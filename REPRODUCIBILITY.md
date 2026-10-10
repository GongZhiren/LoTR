# Reproducibility guide

This document fixes the experimental contract behind the paper's numbers and
explains what can and cannot be reproduced exactly.

## 1. Experimental boundary

- **One artifact per backbone.** Each backbone is compiled once from a pooled
  compilation bank (GSM8K, MMLU, FOLIO, HotpotQA; about 200 problems per dataset
  under each of the eight paradigms). The same artifact is reused for every
  evaluation dataset and paradigm reported for that backbone.
- **Disjoint data.** No evaluation question is used for clustering, probe
  fitting, template fitting, or hyperparameter selection.
- **Matched control.** Every LoTR number is compared with an Identity arm that
  uses the same questions, prompts, paradigm, decoding seed, stopping limits,
  answer parser, and scorer, with every head gate fixed to 1.
- **Equal-weight aggregation.** Panel averages weight datasets equally.

The constants live in four files:

| File | Content |
|---|---|
| `configs/method.yaml` | state basis, probes, template fitting, online routing |
| `configs/models.yaml` | checkpoints, precision, 4-bit loading, probe scale β |
| `configs/paradigms.yaml` | decoding, sampling, and search budgets of the eight paradigms |
| `configs/paper_panels.yaml` | benchmark membership, metrics, and aggregation per panel |

## 2. Offline compilation

| Stage | Specification |
|---|---|
| Sentences | split at the first tokens of `"\n"`, `"."`, `".\n"`; a span includes its delimiter; tokens after the last delimiter are not a sentence |
| Readouts | mean hidden state of every layer over the sentence span (`hidden_states[l + 1]`; the last layer is the final-norm output) |
| State basis | correct trajectories only; standardize, PCA-3 (fitted on a seeded ≤32k subset), row-normalize; K-means initialization on the subset, then 12 shuffled mini-batch passes; K = 6, seed 42 |
| Soft targets | α* = 0.85 · softmax(−‖r̃ − c_k‖² / 2τ²) + 0.15 · one-hot, τ = 1 |
| Probes | one linear sigmoid probe per routed layer (3 … L−1), BCE on soft targets, AdamW lr 1e-2, wd 1e-4, 30 epochs, batch 256; per-layer checkpoint with the lowest BCE on a seeded 10% split |
| Template pools | every sentence is assigned to the argmax state of the final-layer probe; trajectories are visited in a seeded order (seed 42); the first 64 correct and 64 incorrect sentences of each state enter its pools |
| Template objective | per state, optimize gate logits θ ∈ ℝ^{L×H} (init 3.0, layers 0–2 fixed to 1) with Adam (lr 0.05, 80 steps): −ℓ̄(correct) + 0.3 · ℓ̄(incorrect) + 0.3 · mean(1 − σ(θ))², 12 + 12 sentences per step (seed 0), batch 4 |

`ℓ̄` is the token-averaged teacher-forced log-likelihood of a sentence's token
prefix (the prompt, the preceding reasoning, and the sentence) under the gated
backbone. As in the code that produced the paper's artifacts, the prefix is
truncated to its first 160 tokens and prefixes shorter than 8 tokens are
skipped (`template_fitting.max_tokens` / `min_tokens`).

## 3. Online routing

| Item | Specification |
|---|---|
| Gate location | concatenated head outputs, immediately before `o_proj` |
| Update trigger | a delimiter token closing a sentence of ≥ 6 tokens, ≥ 2 tokens after the previous update, at most 8 updates per generation call |
| Readout | mean hidden state of each routed layer over the closed sentence (delimiter excluded) |
| Mixture | independent sigmoid activations σ(β · logits); β = 0.5 (Llama, Mixtral), 0.25 (Qwen) |
| Gates | Σ_k q_k M_k, clipped to [0, 1]; layers 0–2 stay at 1 |
| Causality | a new route applies from the boundary position on; earlier positions keep their gates; no key–value cache |

## 4. Determinism and expected variation

- Clustering, PCA subset, probe split, and pool visiting order use seed 42;
  template mini-batches use seed 0.
- Sampled paradigms (self-consistency, best-of-N, and the expansion steps of
  constrained beam and mini-MCTS) draw from a per-problem seed derived from the
  problem id, so the Identity and LoTR arms see common random numbers.
- Exact floating-point equality across GPU types, drivers, and library versions
  is not expected. Re-extracted readouts match the archived ones used for the
  paper at cosine ≥ 0.997; recompiling therefore yields an artifact close to,
  but not bit-identical with, the released one. Use the released artifacts to
  reproduce the paper's routing exactly.
- Compare arms on matched questions and seeds from the raw per-problem records,
  never from rounded table entries.

## 5. Hardware

Llama-3.1-8B and Qwen2.5-14B run in bf16; Mixtral-8×7B runs with 4-bit weights
(bitsandbytes default 4-bit type) and bf16 compute. Template fitting needs
gradients only for the small `[L, H]` gate-logit tensor. Compiling the final
Llama templates (80 updates per state, 12 + 12 sentences per update) takes
about 20 minutes on one 48 GB RTX 6000 Ada; trajectory collection and readout
extraction dominate the offline cost.

## 6. Recommended verification sequence

1. `python scripts/verify_artifacts.py` and `pytest` on CPU.
2. Run one paradigm on a small slice of one benchmark with `--identity` and
   with the released artifact; confirm identical ids, prompts, and seeds.
3. Scale to the full panels in `configs/paper_panels.yaml`.
