<div align="center">

# LoTR

### Logic-of-Thought Routing for Plug-and-Play Reasoning of LLMs

**Reasoning paradigms decide *how* a model reasons from the outside. LoTR decides
*which internal pathway* carries each reasoning step, by reading the model's
current logic state and softly routing its attention heads — with frozen weights.**

<p align="center">
  <a href="https://gongzhiren.github.io/personal-website/"><strong>Zhiren Gong</strong></a>, Ming Xiao, Chau Yuen, Wei Yang Bryan Lim
</p>

<table>
  <tr>
    <td align="center">
      <a href="#citation"><strong>📄 Citation</strong></a><br>
      <sub>Software citation and paper status</sub>
    </td>
    <td align="center">
      <a href="https://gongzhiren.github.io/LoTR-website/"><strong>🌐 Explore the project</strong></a><br>
      <sub>Visual story and interactive results</sub>
    </td>
    <td align="center">
      <a href="https://gongzhiren.github.io/LoTR-website/tutorial.html"><strong>▶ Watch the tutorial</strong></a><br>
      <sub>A three-minute guided walkthrough</sub>
    </td>
    <td align="center">
      <a href="#released-artifacts"><strong>📦 Use the artifacts</strong></a><br>
      <sub>Route without recompiling</sub>
    </td>
  </tr>
</table>

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![Artifacts](https://img.shields.io/badge/paper_artifacts-3_backbones-brightgreen.svg)](#released-artifacts)
[![CI](https://github.com/GongZhiren/LoTR/actions/workflows/ci.yml/badge.svg)](https://github.com/GongZhiren/LoTR/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Why LoTR?](#why-lotr) · [Results](#headline-results) · [Quick start](#quick-start) · [Artifacts](#released-artifacts) · [Compile your own](#compile-an-artifact-end-to-end) · [Reproducibility](REPRODUCIBILITY.md) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/fig_overview.png" alt="LoTR overview: offline logic-state compilation and online plug-in head routing under an unchanged external reasoning paradigm" width="100%">
</p>

<p align="center"><em>Offline, LoTR compiles a basis of recurring logic states and one head-gate template per state. Online, a lightweight probe reads the current state mixture at every sentence boundary and re-blends the templates into soft gates over attention heads, while the external paradigm stays untouched.</em></p>

## News

- **October 2026 — public release.** Reference implementation of the full
  pipeline, the eight outer reasoning paradigms, benchmark-native scorers, and
  the three compiled artifacts used in the paper.

## Why LoTR?

Chain-of-thought, plan-and-solve, self-refine, sampling, and tree search all
prescribe an *external* reasoning strategy. Whatever the strategy, the model
executes it through one fixed internal computation pathway, never checking
whether that pathway suits the logic the current step requires. LoTR adds the
missing internal control:

- **logic states** — a small basis (K = 6) of recurring internal execution
  regimes, clustered from sentence-level hidden readouts pooled across
  paradigms, so the basis is shared rather than strategy-specific;
- **pathway templates** — one attention-head gate template per state, fitted by
  gradient with the backbone frozen;
- **plug-in routing** — at every sentence boundary, layer-wise probes infer a
  *non-exclusive* state mixture and blend the cached templates into soft gates
  for the next sentence. Prompts, sampling, and search are unchanged.

One artifact per backbone (a few MiB) is reused for every dataset and every
paradigm.

## Headline results

<table>
  <tr>
    <td align="center"><strong>3 backbones</strong><br><sub>Llama-3.1-8B, Qwen2.5-14B, Mixtral-8×7B</sub></td>
    <td align="center"><strong>10 benchmarks</strong><br><sub>QA, science, code, logic, commonsense</sub></td>
    <td align="center"><strong>8 paradigms</strong><br><sub>from Vanilla to Mini-MCTS</sub></td>
    <td align="center"><strong>+3.60%</strong><br><sub>average matched gain across backbones</sub></td>
  </tr>
  <tr>
    <td align="center"><strong>+5.37%</strong><br><sub>Llama 8 × 8 macro (49.5 → 52.2)</sub></td>
    <td align="center"><strong>51 / 64</strong><br><sub>Llama cells improved or tied</sub></td>
    <td align="center"><strong>+0.15%</strong><br><sub>change in completion tokens</sub></td>
    <td align="center"><strong>3 / 3</strong><br><sub>backbones above the mean of 4 plug-in baselines</sub></td>
  </tr>
</table>

<p align="center">
  <img src="assets/fig_results.png" alt="Llama-3.1-8B macro accuracy across eight paradigms (Identity vs LoTR), and the state-basis ablation (Identity, single-state K=1, LoTR K=6)" width="92%">
</p>

<p align="center"><em>Left: Llama-3.1-8B macro accuracy per paradigm, LoTR (solid) vs. the matched Identity arm (dashed). Right: collapsing the basis to a single state removes the gain, so the improvement comes from logic-indexed routing.</em></p>

## Quick start

### Install

```bash
git clone https://github.com/GongZhiren/LoTR.git
cd LoTR
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -e '.[quantization]'   # only for 4-bit Mixtral
```

Llama-3.1 and Mixtral checkpoints are gated on Hugging Face: accept their
licenses and run `hf auth login` first.

### Verify the release (CPU, seconds)

```bash
python scripts/verify_artifacts.py
pytest
```

```text
ok   llama_3_1_8b   K=6 layers=32 heads=32 probe_scale=0.5
ok   qwen_2_5_14b   K=6 layers=48 heads=40 probe_scale=0.25
ok   mixtral_8x7b   K=6 layers=32 heads=32 probe_scale=0.5
all artifacts verified
```

### Route a reasoning paradigm with a released artifact

Prepare a benchmark JSONL with one problem per line,
`{"id": ..., "question": ..., "choices": [...], "answer": ...}` (`choices` only
for multiple-choice tasks; HumanEval rows also carry `tests` and
`entry_point`). Benchmark keys, task types, and metrics are listed in
[`configs/paper_panels.yaml`](configs/paper_panels.yaml). Then run the same
paradigm twice — once with identity gates and once with LoTR:

```bash
# Identity arm: identical prompts, decoding, parser, and scorer; every gate fixed to 1
python scripts/run_paradigm.py --model-key llama_3_1_8b --dataset boolq \
  --paradigm chain_of_thought --data data/boolq.jsonl --identity \
  --output results/boolq_cot_identity.jsonl

# LoTR arm: the released artifact is selected from --model-key
python scripts/run_paradigm.py --model-key llama_3_1_8b --dataset boolq \
  --paradigm chain_of_thought --data data/boolq.jsonl \
  --output results/boolq_cot_lotr.jsonl
```

Each output row records the prediction, its benchmark-native score, completion
tokens, and the number of routing updates; `scripts/score_predictions.py`
aggregates rows into per-dataset scores and the equal-weight macro. Paradigm keys are `vanilla`,
`chain_of_thought`, `plan_and_solve`, `self_refine`, `self_consistency`,
`best_of_n`, `constrained_beam`, and `mini_mcts`; their decoding and search
budgets live in [`configs/paradigms.yaml`](configs/paradigms.yaml).

### Use LoTR inside your own code

```python
from lotr.artifact import load_artifact
from lotr.generation import Generator
from lotr.model import load_model
from lotr.prompts import chat_prompt_ids

bundle = load_model("meta-llama/Meta-Llama-3.1-8B-Instruct", device="cuda:0")
artifact = load_artifact("artifacts/paper-v1/llama_3_1_8b")
lotr = Generator(bundle, artifact, probe_scale=0.5)   # Generator(bundle) = Identity arm

prompt_ids = chat_prompt_ids(bundle.tokenizer, "Is 391 a prime number? Think step by step.")
out = lotr.generate(prompt_ids, max_new_tokens=256, temperature=0.0)
print(bundle.tokenizer.decode(out.completion_ids), out.routing_updates)
```

Any paradigm in `lotr.paradigms` accepts such a generator, so LoTR plugs into
an outer strategy without touching its prompts or search.

## Released artifacts

```text
artifacts/paper-v1/
├── manifest.json                 byte size and SHA256 of every file
└── <model-key>/
    ├── metadata.json             shapes, foundation layers, probe scale, fitting constants
    ├── centroids.npy             [K, 3] logic-state centroids in PCA-3 space
    ├── probes.pt                 one [K, D] sigmoid probe per routed layer (layers 3 .. L-1)
    └── templates.pt              [K, L, H] head-gate templates in [0, 1]
```

| Model key | Checkpoint | Precision | Probe scale β | Templates |
|---|---|---|---:|---|
| `llama_3_1_8b` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | bf16 | 0.50 | 6 × 32 × 32 |
| `qwen_2_5_14b` | `Qwen/Qwen2.5-14B-Instruct` | bf16 | 0.25 | 6 × 48 × 40 |
| `mixtral_8x7b` | `mistralai/Mixtral-8x7B-Instruct-v0.1` | 4-bit, bf16 compute | 0.50 | 6 × 32 × 32 |

These are the exact artifacts behind the paper's results. They contain only
learned parameters — no prompts, trajectories, or benchmark data.

## Compile an artifact end to end

<details>
<summary><strong>1. Collect compilation trajectories</strong></summary>

Run the eight paradigms on a compilation split that is disjoint from every
evaluation set (the paper pools GSM8K, MMLU, FOLIO, and HotpotQA, 200 problems
per dataset and paradigm). `run_paradigm.py` stores the token-level reasoning
trace (`segments`) and correctness of every run, which is all compilation needs:

```bash
for p in vanilla chain_of_thought plan_and_solve self_refine \
         self_consistency best_of_n constrained_beam mini_mcts; do
  python scripts/run_paradigm.py --model-key llama_3_1_8b --dataset gsm8k \
    --paradigm $p --data data/compile/gsm8k.jsonl --identity \
    --output work/llama/compile_gsm8k_$p.jsonl
done
cat work/llama/compile_*.jsonl > work/llama/trajectories.jsonl
```

</details>

<details>
<summary><strong>2. Extract sentence readouts</strong></summary>

```bash
python scripts/extract_readouts.py --model-key llama_3_1_8b \
  --trajectories work/llama/trajectories.jsonl --output-prefix work/llama/bank
```

Sentences close at the delimiter tokens of `"\n"`, `"."`, and `".\n"`; each
sentence readout is the mean hidden state of every layer over its span.

</details>

<details>
<summary><strong>3. Compile the state basis, probes, and templates</strong></summary>

```bash
python scripts/compile_artifact.py --model-key llama_3_1_8b \
  --readouts work/llama/bank --output artifacts/my-llama
```

The compiler standardizes final-layer readouts of correct trajectories,
projects them to PCA-3, clusters K = 6 states, fits one probe per routed layer
on soft targets, and gradient-fits one head-gate template per state on
balanced correct/incorrect sentence pools. All constants are in
[`configs/method.yaml`](configs/method.yaml).

</details>

## How routing is applied

- **Where:** concatenated head outputs are scaled immediately before each
  attention output projection (`o_proj`); layers 0–2 always keep identity gates.
- **When:** only at sentence boundaries (≥ 6 tokens since the last boundary,
  cooldown 2, at most 8 updates per generation call).
- **How:** independent sigmoid state activations σ(β · probe logits) mix the
  templates, followed by an elementwise clip to [0, 1].
- **Causality:** a route inferred at a boundary applies only from that position
  on; earlier positions keep the gates they were generated with, so generation
  runs without a key–value cache.

## Repository layout

```text
src/lotr/             gating hooks, routing, generation, compilation, paradigms, scoring
scripts/              paradigm runner, readout extraction, artifact compilation, verification
configs/              method constants, backbones, paradigm budgets, paper panels
artifacts/paper-v1/   the three compiled artifacts used in the paper
tests/                CPU tests of the method contract and released artifacts
```

The release covers LoTR and the paper's core evaluation. It intentionally
excludes model weights, benchmark data, generated trajectories and caches, the
standalone intervention baselines, plotting scripts, and auxiliary diagnostics.

## Citation

The paper and its BibTeX entry will be linked here once publicly available.
Until then, please cite this repository via [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE). Model checkpoints and datasets
retain their original licenses and terms of use.
