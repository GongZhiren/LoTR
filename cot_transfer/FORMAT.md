# How does answer formatting affect DROP scores?

This comparison uses the same 400 validation questions from 157 passages in all four conditions. Each model answers every question once per condition. Both arms use greedy CoT, with one call and up to 768 new tokens. The two prompts differ only by [one instruction](instruction.txt), appended after the question and before the CoT cue. We use the same controller for both prompts on a given backbone.

| Prompt | Identity | LoTR |
|---|---|---|
| Standard | Original question | Original question with routing |
| Concise | Question with the answer-format instruction | Same input with routing |

## Run

From the LoTR checkout, run the following commands after following the [installation instructions](README.md#quick-start).

```bash
python cot_transfer/drop_format.py --model llama --plan
python cot_transfer/drop_format.py --model llama
python cot_transfer/drop_format.py --model llama --score-only
```

The first command checks the data and prints the four generation commands and two scoring commands. Pass `--source path/to/drop.jsonl` to provide local data in the [LoTR data format](https://github.com/GongZhiren/LoTR/blob/main/scripts/prepare_data.py). Use the standard input with no added instruction. The runner verifies each row against the fixed list before creating both prompts.

Run each model separately using its short name. Once all five are complete, use the following command to aggregate the paired results and compute intervals.

```bash
python cot_transfer/drop_format.py --model all --score-only
```

## Interpret the scores

The [results table](results/format.csv) gives Identity and LoTR scores for each prompt. We use normalized token F1 against the first reference span. The interaction is the change in LoTR's gain when the instruction is added. The primary estimate averages that change over Qwen3 32B and Llama 3.1 70B. Intervals use 20,000 paired bootstrap samples of passages, drawing the same passages across arms, prompts and models. A prompt change may affect the reasoning as well as the answer format.

The default score removes one immediately repeated final-answer label from the selected answer. For example, the answer in “Final answer: The final answer is 19.” becomes “19.”. The comparison retains the second label. The same completions, votes and references enter both calculations. Fields labeled “keep” refer to this comparison. The initial prompt comparison used the retained label. Both versions are available because they differ in their sensitivity to formatting.

Apply the same diagnostic to other open-answer predictions from the LoTR runner by passing one or more JSONL files from the same evaluation. For example, after the first run above use

```bash
python cot_transfer/open_answer.py runs/cot_transfer/format/llama/standard/*.jsonl
```
