# Plan-and-Solve across backbones

Each model writes a plan of up to 96 tokens and solves the task in up to 384 tokens. Both calls use greedy decoding. The routed branch uses the same controller for planning and solving. Score the final answer and count tokens in both calls.

From the [repository root](../README.md#quick-start), install the project and obtain the [backbone](../docs/SOURCES.md). Print the bundled means, preview the evaluation, then run it.

~~~bash
python plan_transfer/summarize.py
PLAN_ONLY=1 bash plan_transfer/reproduce.sh qwen32 runs/preview-ps
bash plan_transfer/reproduce.sh qwen32
~~~

The first argument selects llama_3_1_8b, mixtral_8x7b, qwen32, llama70 or qwen_2_5_14b. The optional second argument specifies a fresh output directory. Set CHECKPOINT to the local base model and DATA_SOURCE to a directory of prepared task JSONL files to use local inputs. The runner loads the corresponding bundled controller. Mixtral requires the quantization extra described in the installation instructions.

[Task results](shared_ps.csv) use the 800 [shared questions](../REPRODUCIBILITY.md#shared-questions-across-backbones). The mean weights QASC, ScienceQA-text and BoolQ accuracy and DROP answer F1 equally. Gains in the CSV are percentage-point differences from Identity under the same procedure. Figure 1 averages all five backbones. The separate transfer mean excludes the 8B reference. The comparison in Figure 1 and Table 4 uses these scores, three Self-Consistency seeds on these questions, and both greedy CoT sets.

Run the following command to print all three comparisons and the corresponding controller sizes.

~~~bash
python cot_transfer/summarize.py
~~~

## Comparing plans

To reproduce the breakdown by plan agreement, run the following after evaluation.

~~~bash
python plan_transfer/compare_plans.py runs/plan_and_solve/qwen32
~~~

Use --checkpoint with a local tokenizer directory if needed. This step only decodes the stored plan tokens. It compares the stripped text supplied to each solver. The two contributions sum to the overall gain before rounding. To print the bundled breakdown without generation, run python plan_transfer/summarize.py.
