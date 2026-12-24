# CoT transfer with LoTR

Run the same greedy Chain-of-Thought procedure with Identity and LoTR. Each prediction uses one model call with a limit of 768 new tokens and no sampling. Use one fixed controller per backbone across both sets.

## Quick start

Run from the repository root after [installation](../README.md#quick-start) and [obtaining the backbone](../docs/SOURCES.md).

```bash
python cot_transfer/cot_transfer.py --model llama --panel shared --plan
python cot_transfer/cot_transfer.py --model llama --panel shared
```

The first command prepares the four datasets and prints the commands. The second runs both arms and writes `runs/cot_transfer/shared/llama/scores.json`. Model keys are `llama`, `qwen`, `mixtral`, `qwen32` and `llama70`. Pass `--checkpoint` with the matching local model directory to use local weights.

| Panel | Questions | Purpose |
|---|---:|---|
| `shared` | 800 | Compare CoT and three-seed Self-Consistency on identical questions. |
| `replication` | 800 | Repeat the four-task CoT evaluation on other questions. |

Pass `--source` with a folder of normalized JSONL inputs to prepare data offline. Use benchmark file names such as `qasc.jsonl` or `scienceqa_text.jsonl`. Use a fresh `--output-dir` for a separate run.

## Answer format on DROP

[Compare two instructions](FORMAT.md) on 400 other questions from 157 passages. Retaining a repeated answer label is a separate scoring sensitivity check on unchanged outputs.

## Four-task replication

Run all five models on 800 other questions, keeping the controller, CoT budget and scorer fixed for each model.

```bash
python cot_transfer/cot_transfer.py --panel replication --model qwen --plan
python cot_transfer/cot_transfer.py --panel replication --model qwen
```

Each of the four tasks contributes 200 questions. QASC uses a separate validation subset previously used in a Qwen2.5 evaluation. We evaluate all eight choices. ScienceQA-text uses the text-only test split. BoolQ and DROP each contribute 200 distinct validation passages, one question per passage. The manifest fixes the ordered IDs and input digests. See [the replication results](results/replication.csv) for scores by model and task.

## Results and scoring

Run `python cot_transfer/summarize.py` to see all panel scores without downloading any models. The two panel CSV files in [results](results/) preserve the two arms, gains in points and mean completion tokens per question. In the shared evaluation, the three accuracy datasets have equal weight in the accuracy column. Each contributes one quarter of the overall score, with the remaining quarter from DROP F1.

Table 4 gives absolute differences in percentage points. Figure 1 uses relative changes. For each backbone and strategy, average the matched scores over the four tasks in each arm before dividing the difference by the Identity mean. Average the two CoT sets or the three SC seeds before computing the ratio. [Plan-and-Solve](../plan_transfer/README.md) uses the shared set. In the final block, `all_five` averages the five percentages with equal weight and `llama70` gives the diamond markers. The `transfer` row excludes Llama 8B.

The following comparison holds the question set fixed and uses the shared questions only.

| Backbone | CoT gain in points | SC gain in points |
|---|---:|---:|
| Llama 3.1 8B | +2.87 | +2.10 |
| Qwen2.5 14B | +1.55 | -0.67 |
| Mixtral 8×7B | +0.62 | +1.29 |
| Qwen3 32B | -0.92 | +0.18 |
| Llama 3.1 70B | +2.81 | +2.26 |

For SC, follow the [shared evaluation instructions](../REPRODUCIBILITY.md#shared-questions-across-backbones) in LoTR. Each row averages seeds 42, 43 and 44 with three candidates per question and seed. Token counts include all candidates. CoT uses one greedy call. For Mixtral, install the additional quantization dependencies with `python -m pip install -e '.[quantization]'`.

DROP uses normalized token F1 against the first reference span. Each four-task panel gives equal weight to the four task means. The two-set mean averages those two gains. Each count of improvements uses the unrounded gain within a model and strategy.
