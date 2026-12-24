# LoTR

## Five-backbone release

- Load controllers for Llama 3.1 8B, Qwen2.5 14B, Mixtral 8×7B, Qwen3 32B and Llama 3.1 70B. The 70B model uses five states and the other four use six.
- Compare greedy Chain-of-Thought, Plan-and-Solve and three-candidate Self-Consistency across all five backbones. Run `python cot_transfer/summarize.py` for the five-model table and relative gains.
- Inspect [which plans change](plan_transfer/README.md#comparing-plans) and [how routing changes a vote](REPRODUCIBILITY.md#when-routing-changes-the-vote).
- Compare one and six states on Llama 8B, run eight reasoning procedures, or train a controller from tokenized trajectories.
- Compute score and token changes from the bundled results with `python scripts/summarize_results.py`.
