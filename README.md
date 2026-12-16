<div align="center">

# LoTR

### Logic-of-Thought Routing for Plug-and-Play Reasoning of LLMs

Zhiren Gong · Ming Xiao · Chau Yuen · Wei Yang Bryan Lim

[Project](https://gongzhiren.github.io/LoTR-website/) · [Video tutorial](https://gongzhiren.github.io/LoTR-website/tutorial.html) · [Results](results/) · [Controllers](#bundled-controllers) · [Reproduction guide](REPRODUCIBILITY.md) · [Citation](#citation)

</div>

**LoTR adapts attention heads as a reasoning trace unfolds.** At a sentence boundary, small probes read the frozen model's activations. Their scores mix learned head-scaling templates for the next step. The same controller works across prompts, sampling strategies and search procedures on its backbone.

<p align="center"><img src="assets/fig_overview.png" width="96%" alt="LoTR learns state probes and attention-head templates offline, then combines the templates at reasoning boundaries during generation."></p>

## Quick start

Use Python 3.10 or newer. The first example uses a real controller and synthetic layer readouts on CPU. It requires no model download.

```bash
git clone https://github.com/GongZhiren/LoTR.git
cd LoTR
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data]'
python scripts/quickstart.py
```

The example returns six state weights per layer and a 32 × 32 matrix of head gates. To train a miniature controller and evaluate it on CPU, run `python scripts/smoke_train.py`.

### Try a paired evaluation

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

## Selected results

Run `python scripts/summarize_results.py` to compute the means below from the bundled CSVs. The [reproduction guide](REPRODUCIBILITY.md) covers generation and scoring.

On [Llama 3.1 8B](results/llama/main.csv), a single 2.76 MiB controller raises the mean score from **51.31 to 53.93** across eight tasks and eight procedures. This is a **5.11% relative gain** with **0.12% fewer completion tokens** at the same call budget.

### Self-Consistency across backbones

Each model draws three candidates per question on the [same 800 questions](REPRODUCIBILITY.md#shared-questions-across-backbones). Scores give equal weight to QASC, ScienceQA-text, BoolQ and DROP. Changes use unrounded scores.

| Backbone | Identity | LoTR | Change (pp) |
|---|---:|---:|---:|
| [Qwen2.5 14B](results/qwen/shared.csv) | 72.21 | **72.50** | +0.28 |
| [Mixtral 8×7B](results/mixtral/shared.csv) | 47.89 | **49.28** | +1.39 |
| [Qwen3 32B](results/qwen32/shared.csv) | 76.39 | **77.82** | +1.43 |
| [Llama 3.1 70B](results/llama70/shared.csv) | 78.17 | **79.95** | +1.77 |

See [all results](results/) for task scores, the expanded 1,000-question comparison and the effect of switching procedures on Mixtral.

### What changes with multiple states?

On Llama 3.1 8B, the six-state controller improves the three-task mean by **2.96 percentage points** over Identity and **2.84 points** over a separately fitted one-state controller. Each task averages Vanilla, chain-of-thought, Self-Consistency and Best-of-N.

| Controller | BoolQ | DROP F1 | ScienceQA-text | Mean |
|---|---:|---:|---:|---:|
| Identity | 75.0 | 11.7 | 74.1 | 53.6 |
| One state | 72.9 | **16.3** | 72.0 | 53.7 |
| LoTR, six states | **79.4** | 13.9 | **76.4** | **56.6** |

[Per-task and procedure scores](results/llama/state_count.csv) · [Reproduce the comparison](REPRODUCIBILITY.md#state-count-comparison)

## Bundled controllers

| Backbone | Model key | Precision | Probe scale | Files |
|---|---|---|---:|---|
| Llama 3.1 8B Instruct | `llama_3_1_8b` | BF16 | 0.50 | [K = 6](artifacts/paper-v1/llama_3_1_8b/) · [K = 1](artifacts/llama-k1/) |
| Qwen2.5 14B Instruct | `qwen_2_5_14b` | BF16 | 0.25 | [K = 6](artifacts/paper-v1/qwen_2_5_14b/) |
| Mixtral 8×7B Instruct v0.1 | `mixtral_8x7b` | 4-bit FP4, BF16 compute | 0.50 | [K = 6](artifacts/paper-v1/mixtral_8x7b/) |
| Qwen3 32B | `qwen32` | BF16 | 0.50 | [K = 6](artifacts/scale/qwen32/) |
| Llama 3.1 70B Instruct | `llama70` | BF16 | 0.50 | [K = 5](artifacts/scale/llama70/) |

The controller files ship with the repository. Obtain each backbone separately under its own terms. Mixtral also needs `python -m pip install -e '.[quantization]'`.

```python
from lotr import load_artifact

controller = load_artifact("artifacts/paper-v1/qwen_2_5_14b")
print(controller.templates.shape)  # [6 states, 48 layers, 40 heads]
```

The [four-task comparison](REPRODUCIBILITY.md#larger-backbones) uses three-candidate Self-Consistency on 32B and 70B models. The [assignment experiments](REPRODUCIBILITY.md#state-and-head-assignment) hold gate values fixed at each prefix. On Llama 8B, the [learned head layout](results/llama/layout.csv) scores 3.01 points above a random permutation on average across three procedures. The [guide](REPRODUCIBILITY.md) also covers benchmark preparation, all eight procedures and training a controller on your own trajectories.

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
