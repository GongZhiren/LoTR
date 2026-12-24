# Models and data

The [MIT license](../LICENSE) covers the LoTR implementation. Backbone weights, tokenizers, datasets and benchmark tests come from their respective providers. Check the linked terms before downloading or redistributing them. Keep credentials in the local Hugging Face login or credential store.

| Backbone | Source |
|---|---|
| Llama 3.1 8B Instruct | [Meta](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct) |
| Qwen2.5 14B Instruct | [Qwen](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct) |
| Mixtral 8×7B Instruct v0.1 | [Mistral AI](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1) |
| Qwen3 32B | [Qwen](https://huggingface.co/Qwen/Qwen3-32B) |
| Llama 3.1 70B Instruct | [Meta](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct) |

## Source splits

The counts below cover the main Llama 8B, Qwen2.5 14B and Mixtral panels. Llama 8B and the four transfer backbones share 200 validation items each from QASC, ScienceQA-text, BoolQ and DROP in the `shared` panel. The separate `scale` panel selects 300 QASC, 300 ScienceQA-text, 200 BoolQ and 200 DROP questions from validation. Each panel has its own ordered question list. A source split called *train* can supply held-out evaluation questions for a dataset outside the controller bank. The panel comparison always uses the same items in each arm.

| Dataset | Upstream source and split | Use |
|---|---|---|
| BoolQ | [Google](https://huggingface.co/datasets/google/boolq) validation | 200, Llama and Qwen |
| DROP | [DROP](https://huggingface.co/datasets/ucinlp/drop) validation | 250, Llama and Mixtral |
| HumanEval | [OpenAI](https://huggingface.co/datasets/openai/openai_humaneval) test | 50, Llama and Mixtral |
| QASC | [AllenAI](https://huggingface.co/datasets/allenai/qasc) | 250 validation for Llama and Mixtral, 100 train for Qwen |
| ScienceQA | [ScienceQA](https://github.com/lupantech/ScienceQA), text only | 250 validation for Llama, 100 train for Qwen |
| MMLU | [CAIS](https://huggingface.co/datasets/cais/mmlu), all | 250 test for Llama and Qwen, 200 auxiliary train for compilation |
| NarrativeQA | [DeepMind](https://huggingface.co/datasets/deepmind/narrativeqa) test | 132, Llama, summary context |
| FOLIO | [FOLIO](https://huggingface.co/datasets/tasksource/folio) | 101 validation for Llama, 200 train for compilation |
| CODAH | [CODAH](https://huggingface.co/datasets/jaredfern/codah) train | 100 for Qwen and 250 for Mixtral |
| HellaSwag | [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) train | 100, Qwen |
| GSM8K | [OpenAI](https://huggingface.co/datasets/openai/gsm8k) main, train | 200 for compilation |
| HotpotQA | [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) distractor, train | 200 for compilation |

The [selection manifest](../configs/splits.json) stores ordered IDs and content checksums for the normalized questions, references, choices and tests. This preserves the evaluation seeds across upstream row reordering. It contains no question texts or model predictions. To use a local normalized export, add `--source path/to/file.jsonl` to the preparation command. Custom datasets can go directly to the single-procedure runner.

## Additional CoT evaluations

The [single-call experiments](../cot_transfer/README.md) use the shared panel and a second 800-question set with separate validation items for QASC, BoolQ and DROP and text-only test questions for ScienceQA. The [answer-format comparison](../cot_transfer/FORMAT.md) uses 400 additional DROP validation questions from 157 passages. Their selection files store IDs and checksums. The data preparation commands retrieve the items from the sources above.

## Software

The implementation uses PyTorch, Transformers, Accelerate, NumPy, scikit-learn and PyYAML. Dataset downloads use Hugging Face Datasets and the official ScienceQA repository. Four-bit loading uses bitsandbytes. See [installation metadata](../pyproject.toml) for version ranges and [the tested environment](../requirements-tested.txt) for a reference set.
