<p align="center">
  <a href="https://gongzhiren.github.io/LoTR-website/"><img src="assets/lotr-banner.png" width="100%" alt="LoTR · Logic-of-Thought Routing"></a>
</p>

<h2 align="center">Logic-of-Thought Routing for Plug-and-Play Reasoning of LLMs</h2>

<p align="center">
  LoTR adapts attention heads at each step with frozen weights and no separate routing call.<br>
  <strong>5.11% higher mean score</strong> on Llama 3.1 8B with <strong>0.12% fewer completion tokens on average</strong>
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

A single **2.76 MiB** controller raises the Llama 3.1 8B mean score from **51.31 to 53.93** across eight benchmarks. All eight procedures improve on average, with the largest gains in Chain-of-Thought and Self-Consistency.

![Llama 3.1 8B results by procedure. Chain-of-Thought gains 5.06 points and Self-Consistency gains 4.80 points. The eight-procedure mean gain is 2.62 points.](assets/procedure-gains.svg)

Identity runs the same procedure without routing. Scores weight the benchmarks equally. We compute gains in percentage points before rounding.

[View all 64 comparisons](results/llama/main.csv) · [Reproduce the main results](REPRODUCIBILITY.md#main-panels)

### Five backbones on the same 800 questions

We fit one controller per backbone. For each of three sampling seeds, Self-Consistency draws three candidates per question with and without LoTR. We average QASC, ScienceQA-text, BoolQ and DROP equally, with 200 questions per task.

| Model | Identity → LoTR | Gain | W/T/L | Token change |
|---|---:|---:|---:|---:|
| [Llama 3.1 8B](results/llama/shared.csv) | 57.38 → **59.30** | +1.92 ± 1.14 pp | 3/0/1 | +0.31% |
| [Qwen2.5 14B](results/qwen/shared.csv) | **72.38** → 71.71 | −0.67 ± 1.29 pp | 1/0/3 | −0.63% |
| [Mixtral 8×7B](results/mixtral/shared.csv) | 47.81 → **49.10** | +1.29 ± 0.61 pp | 3/1/0 | +2.73% |
| [Qwen3 32B](results/qwen32/shared.csv) | 75.78 → **75.98** | +0.20 ± 0.66 pp | 2/1/1 | +3.52% |
| [Llama 3.1 70B](results/llama70/shared.csv) | 77.26 → **77.73** | +0.47 ± 1.10 pp | 3/0/1 | +1.41% |

Gains show the mean ± sample standard deviation over seeds. W/T/L counts tasks won, tied or lost against Identity by mean score. Token change compares mean completion tokens per question across all three candidates.

[Scores by task](https://gongzhiren.github.io/LoTR-website/#results) · [Reproduce the shared evaluation](REPRODUCIBILITY.md#shared-questions-across-backbones) · [1,000-question extension](results/README.md#larger-backbones) · [All result tables](results/)

<details>
<summary><strong>What changes with six states instead of one?</strong></summary>

On Llama 3.1 8B, the six-state controller improves the three-task mean by **2.96 percentage points** over Identity and **2.84 points** over a separately fitted one-state controller. Each task averages Vanilla, chain-of-thought, Self-Consistency and Best-of-N.

| Task | Identity | K = 1 | K = 6 |
|---|---:|---:|---:|
| BoolQ | 75.0 | 72.9 | **79.4** |
| DROP F1 | 11.7 | **16.3** | 13.9 |
| ScienceQA-text | 74.1 | 72.0 | **76.4** |
| Mean | 53.6 | 53.7 | **56.6** |

[Per-task and procedure scores](results/llama/state_count.csv) · [Reproduce the comparison](REPRODUCIBILITY.md#state-count-comparison)

Separately, the [learned head layout](results/llama/layout.csv) scores 2.55 points above a random permutation on average across three procedures. The [assignment experiments](REPRODUCIBILITY.md#state-and-head-assignment) hold gate values fixed at each prefix.

</details>

## Quick start

**Try one routing step on CPU.** The example uses the bundled Llama 8B controller and synthetic layer readouts. It requires Python 3.10+ and runs without downloading a language model.

```bash
git clone https://github.com/GongZhiren/LoTR.git
cd LoTR
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data]'
python scripts/quickstart.py
```

The example returns six state weights per layer and a 32 × 32 matrix of head gates.

- **Summarize the results** with `python scripts/summarize_results.py`.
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

The repository includes **five backbone-specific controllers** and a single-state Llama 8B control. Obtain [the base models](docs/SOURCES.md) separately. Each state count links to a ready-to-load checkpoint. Sizes are the combined disk space of the four files in each main controller.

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

For Mixtral, install the quantization extra with `python -m pip install -e '.[quantization]'`.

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

[Prepare data](REPRODUCIBILITY.md#preparing-data) · [Train a controller](REPRODUCIBILITY.md#training-a-controller) · [Evaluate larger models](REPRODUCIBILITY.md#larger-backbones) · [Scoring rules](REPRODUCIBILITY.md#scoring-and-interpretation)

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
