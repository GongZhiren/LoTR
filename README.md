<p align="center">
  <a href="https://gongzhiren.github.io/LoTR-website/"><img src="assets/lotr-banner.png" width="100%" alt="LoTR · Logic-of-Thought Routing"></a>
</p>

<h2 align="center">Logic-of-Thought Routing for Plug-and-Play Reasoning of LLMs</h2>

<p align="center">
  LoTR routes attention at each reasoning step with frozen weights and no separate routing call.<br>
  <strong>4.88% higher mean score</strong> on Llama 3.1 8B with <strong>0.12% fewer completion tokens on average</strong>
</p>

<p align="center">
  <a href="https://gongzhiren.github.io/personal-website/"><strong>Zhiren Gong</strong></a> · Ming Xiao · Chau Yuen · Wei&nbsp;Yang&nbsp;Bryan&nbsp;Lim
</p>

<div align="center">
<table>
  <tr>
    <td align="center" width="230">
      <a href="https://gongzhiren.github.io/LoTR-website/"><strong>🌐 Project</strong></a><br>
      <sub>Routing demo</sub>
    </td>
    <td align="center" width="230">
      <a href="https://gongzhiren.github.io/LoTR-website/tutorial.html"><strong>▶ Tutorial</strong></a><br>
      <sub>2 min 50 sec</sub>
    </td>
    <td align="center" width="230">
      <a href="#quick-start"><strong>⚡ Start</strong></a><br>
      <sub>Run on CPU</sub>
    </td>
  </tr>
</table>
</div>

<p align="center">
  <a href="https://github.com/GongZhiren/LoTR/actions/workflows/ci.yml"><img src="https://github.com/GongZhiren/LoTR/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-078579?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#why-lotr"><strong>Method</strong></a> ·
  <a href="#results"><strong>Results</strong></a> ·
  <a href="#bundled-controllers"><strong>Checkpoints</strong></a> ·
  <a href="REPRODUCIBILITY.md"><strong>Reproduce</strong></a> ·
  <a href="#citation"><strong>Citation</strong></a>
</p>

## Why LoTR?

A model solving a word problem may set up an equation, calculate an answer, then check a constraint. **Should the same attention heads carry the same weight at every step?**

LoTR learns **recurring logic states** from reasoning traces and fits a template of head scales for each state. At sentence boundaries, lightweight probes read the current activations. Their scores determine how to mix the templates for the next step. The same controller works across reasoning strategies on its backbone.

<p align="center">
  <a href="https://gongzhiren.github.io/LoTR-website/#method"><img src="assets/fig_overview.png" width="96%" alt="Eight external reasoning strategies share a frozen backbone. Offline compilation learns a state basis and head templates. Online probes mix those templates at sentence boundaries."></a>
</p>

## Results

### One controller across eight reasoning strategies

A single **2.76 MiB** controller raises the Llama 3.1 8B mean score from **51.85 to 54.38** across eight benchmarks. All eight procedures improve on average, with the largest gains in Chain-of-Thought and Self-Consistency.

![Llama 3.1 8B results by procedure. Chain-of-Thought gains 4.35 points and Self-Consistency gains 4.68 points. The eight-procedure mean gain is 2.53 points.](assets/procedure-gains.svg)

Identity runs the same procedure without routing. Scores weight the benchmarks equally. We compute gains in percentage points before rounding.

[View all 64 comparisons](results/llama/main.csv) · [Reproduce the main results](REPRODUCIBILITY.md#main-panels)

### Five backbones across three reasoning strategies

LoTR improves **12 of 15** model–strategy pairs. Each entry shows the relative gain over the same strategy without routing. We give QASC, ScienceQA-text, BoolQ and DROP equal weight.

| Backbone | [Greedy CoT](cot_transfer/README.md) | [Plan-and-Solve](plan_transfer/README.md) | [Self-Consistency](REPRODUCIBILITY.md#shared-questions-across-backbones) |
|---|---:|---:|---:|
| Llama 3.1 8B | +5.73% | +7.31% | +3.61% |
| Qwen2.5 14B | +0.86% | +0.41% | −0.92% |
| Mixtral 8×7B | +1.42% | +0.87% | +2.70% |
| Qwen3 32B | −0.45% | −1.03% | +0.24% |
| Llama 3.1 70B | +2.88% | +3.73% | +2.89% |
| **Five-model mean** | **+2.09%** | **+2.26%** | **+1.70%** |

At **70B**, the four-task mean rises by **2.88% to 3.73%** across the three strategies. Each backbone uses one controller across strategies. Greedy CoT averages two sets of 800 questions. Plan-and-Solve and Self-Consistency use the first set. We compute the relative change in each model’s four-task mean, then average those percentages across models. [Reproduce Figure 1 and Table 4](cot_transfer/README.md#results-and-scoring) with `python cot_transfer/summarize.py`. Table 4 gives the corresponding differences in percentage points.

<details>
<summary><strong>Self-Consistency on the shared 800 questions</strong></summary>

We fit one controller per backbone. For each of three sampling seeds, Self-Consistency draws three candidates per question with and without LoTR. We average QASC, ScienceQA-text, BoolQ and DROP equally, with 200 questions per task.

| Model | Identity → LoTR | Gain | W/T/L | Token change |
|---|---:|---:|---:|---:|
| [Llama 3.1 8B](results/llama/shared.csv) | 58.01 → **60.10** | +2.10 ± 1.00 pp | 3/0/1 | +0.31% |
| [Qwen2.5 14B](results/qwen/shared.csv) | **72.38** → 71.71 | −0.67 ± 1.29 pp | 1/0/3 | −0.63% |
| [Mixtral 8×7B](results/mixtral/shared.csv) | 47.81 → **49.10** | +1.29 ± 0.61 pp | 3/1/0 | +2.73% |
| [Qwen3 32B](results/qwen32/shared.csv) | 75.80 → **75.98** | +0.18 ± 0.62 pp | 2/1/1 | +3.52% |
| [Llama 3.1 70B](results/llama70/shared.csv) | 78.16 → **80.41** | +2.26 ± 1.08 pp | 3/0/1 | +1.41% |

Gains show the mean ± sample standard deviation over seeds. W/T/L counts tasks won, tied or lost against Identity by mean score. Token change compares mean completion tokens per question across all three candidates. Most of the 70B gain comes from DROP. See [how answer formatting affects scores](results/README.md#open-answer-scoring).

</details>

[Scores by task](https://gongzhiren.github.io/LoTR-website/#results) · [Reproduce the shared evaluation](REPRODUCIBILITY.md#shared-questions-across-backbones) · [1,000-question extension](results/README.md#larger-backbones) · [Greedy CoT on two question sets](cot_transfer/README.md) · [All result tables](results/)

<details>
<summary><strong>What changes with six states instead of one?</strong></summary>

On Llama 3.1 8B, the six-state controller improves the three-task mean by **3.01 percentage points** over Identity and **2.95 points** over a separately fitted one-state controller. Each task averages Vanilla, chain-of-thought, Self-Consistency and Best-of-N.

| Task | Identity | K = 1 | K = 6 |
|---|---:|---:|---:|
| BoolQ | 75.0 | 72.9 | **79.4** |
| DROP F1 | 13.8 | **18.2** | 16.2 |
| ScienceQA-text | 74.1 | 72.0 | **76.4** |
| Mean | 54.3 | 54.4 | **57.3** |

[Per-task and procedure scores](results/llama/state_count.csv) · [Reproduce the comparison](REPRODUCIBILITY.md#state-count-comparison)

Separately, the [learned head layout](results/llama/layout.csv) scores 2.63 points above a random permutation on average across three procedures. The [assignment experiments](REPRODUCIBILITY.md#state-and-head-assignment) hold gate values fixed at each prefix.

</details>

## Quick start

**Try a routing step on CPU.** The example uses the bundled Llama 8B controller and synthetic layer readouts. It requires Python 3.10+ and runs without downloading a language model.

```bash
git clone https://github.com/GongZhiren/LoTR.git
cd LoTR
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data]'
python scripts/quickstart.py
```

The example reports state weights of shape `(32, 6)` and head gates of shape `(32, 32)` for the 32-layer Llama 8B backbone. The commands below run locally on CPU.

- **Summarize the main results** with `python scripts/summarize_results.py`.
- **Compare all five models** with `python cot_transfer/summarize.py` for Figure 1 and Table 4.
- **Check all six controllers** with `python scripts/verify_artifacts.py`.
- **Train and evaluate a tiny controller** with `python scripts/smoke_train.py`.

<details>
<summary><strong>Run a paired Llama 3.1 8B evaluation on GPU</strong></summary>

With access to the [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct) weights and a CUDA GPU, compare one chain-of-thought answer with and without routing. The runner loads the bundled controller automatically. Use `--checkpoint` to select a local copy of the backbone.

```bash
python scripts/prepare_data.py --dataset scienceqa_text --panel llama \
  --output data/llama/scienceqa_text.jsonl
python scripts/run_paradigm.py --model-key llama_3_1_8b --dataset scienceqa_text \
  --data data/llama/scienceqa_text.jsonl --paradigm chain_of_thought --limit 1 \
  --identity --output runs/example/identity.jsonl
python scripts/run_paradigm.py --model-key llama_3_1_8b --dataset scienceqa_text \
  --data data/llama/scienceqa_text.jsonl --paradigm chain_of_thought --limit 1 \
  --output runs/example/lotr.jsonl
python scripts/score_predictions.py runs/example/{identity,lotr}.jsonl
```

</details>

## Bundled controllers

The repository includes **five backbone-specific controllers** and a single-state Llama 8B control. Each controller contains probes and head templates. Each state count links to a ready-to-load checkpoint. Sizes are the combined disk space of the four files in each main controller.

| Backbone | Checkpoint | Size |
|---|---|---:|
| Llama 3.1 8B Instruct | [K = 6](artifacts/paper-v1/llama_3_1_8b/) · [K = 1](artifacts/llama-k1/) | 2.76 MiB |
| Qwen2.5 14B Instruct | [K = 6](artifacts/paper-v1/qwen_2_5_14b/) | 5.34 MiB |
| Mixtral 8×7B Instruct v0.1 | [K = 6](artifacts/paper-v1/mixtral_8x7b/) | 2.76 MiB |
| Qwen3 32B | [K = 6](artifacts/scale/qwen32/) | 7.28 MiB |
| Llama 3.1 70B Instruct | [K = 5](artifacts/scale/llama70/) | 12.17 MiB |

```python
from lotr import load_artifact

controller = load_artifact("artifacts/paper-v1/qwen_2_5_14b")
print(controller.templates.shape)  # [6 states, 48 layers, 40 heads]
```

Download each [base model](docs/SOURCES.md) separately. For Mixtral, install the quantization extra with `python -m pip install -e '.[quantization]'`.

<details>
<summary><strong>Model keys, precision and probe scales</strong></summary>

| Model key | Precision | Probe scale |
|---|---|---:|
| `llama_3_1_8b` | BF16 | 0.50 |
| `qwen_2_5_14b` | BF16 | 0.25 |
| `mixtral_8x7b` | 4-bit FP4, BF16 compute | 0.50 |
| `qwen32` | BF16 | 0.50 |
| `llama70` | BF16 | 0.50 |

Pass a key to `--model-key` in the single-procedure runner. See [models.yaml](configs/models.yaml) for the corresponding backbone IDs.

</details>

### Reproduce or train

[Cross-backbone experiments](REPRODUCIBILITY.md#cross-backbone-results) · [Prepare data](REPRODUCIBILITY.md#preparing-data) · [Train a controller](REPRODUCIBILITY.md#training-a-controller) · [Evaluate larger models](REPRODUCIBILITY.md#larger-backbones) · [Scoring rules](REPRODUCIBILITY.md#scoring-and-interpretation)

## Citation

Use the [software citation](CITATION.cff) or the BibTeX entry below.

```bibtex
@misc{gong_lotr,
  title  = {{LoTR}: Logic-of-Thought Routing for Plug-and-Play Reasoning of {LLMs}},
  author = {Gong, Zhiren and Xiao, Ming and Yuen, Chau and Lim, Wei Yang Bryan},
  url    = {https://github.com/GongZhiren/LoTR}
}
```

[MIT license](LICENSE) · [Model and dataset sources](docs/SOURCES.md)
