# LoTR

## Five-backbone release

- Load controllers for Llama 3.1 8B, Qwen2.5 14B, Mixtral 8×7B, Qwen3 32B and Llama 3.1 70B. The 70B model uses five states and the other four use six.
- Evaluate Self-Consistency on the same 800 questions across the four transfer backbones.
- Compare one and six states on Llama 8B, run eight reasoning procedures, or train a controller from tokenized trajectories.
- Compute score and token changes from the bundled results with `python scripts/summarize_results.py`.
