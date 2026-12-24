# Results

From the repository root, run `python scripts/summarize_results.py` to aggregate the main results with Python’s standard library.

For the five-model comparison in Figure 1 and Table 4, run `python cot_transfer/summarize.py`. It reads both greedy CoT sets, the shared Plan-and-Solve results and three-seed Self-Consistency means. See the [aggregation rules](../REPRODUCIBILITY.md#cross-backbone-results).

The main score files give one row per dataset and procedure. Scores use a 0–100 scale. DROP and NarrativeQA use answer F1, HumanEval uses the proportion of programs that pass the tests, and the remaining tasks use accuracy. Identity runs the same procedure without changing head scales.

| Panel | Scores | How to run |
|---|---|---|
| Greedy CoT | [Shared set](../cot_transfer/results/shared.csv) · [Second set](../cot_transfer/results/replication.csv) | [Run both sets](../cot_transfer/README.md) |
| Plan-and-Solve | [Scores](../plan_transfer/shared_ps.csv) · [Plan agreement](../plan_transfer/plan_agreement.csv) | [Run planning and solving](../plan_transfer/README.md) |
| Shared Self-Consistency | [Llama 3.1 8B](llama/shared.csv) · [Qwen2.5 14B](qwen/shared.csv) · [Mixtral 8×7B](mixtral/shared.csv) · [Qwen3 32B](qwen32/shared.csv) · [Llama 3.1 70B](llama70/shared.csv) | [Run shared](../REPRODUCIBILITY.md#shared-questions-across-backbones) |
| Main | [Llama 8B](llama/main.csv) · [Qwen 14B](qwen/main.csv) · [Mixtral](mixtral/main.csv) | [Run main](../REPRODUCIBILITY.md#main-panels) |
| Mixtral Self-Consistency | [Mixtral](mixtral/consistency.csv) | [Run Self-Consistency](../REPRODUCIBILITY.md#mixtral-across-procedures) |
| State count | [Llama 8B](llama/state_count.csv) | [Run state count](../REPRODUCIBILITY.md#state-count-comparison) |
| Head assignment | [Llama 8B](llama/matching.csv) | [Run head assignment](../REPRODUCIBILITY.md#state-and-head-assignment) |
| Head layout | [Llama 8B](llama/layout.csv) | [Run head layout](../REPRODUCIBILITY.md#state-and-head-assignment) |
| Larger backbones | [Qwen3 32B](qwen32/scale.csv) · [Llama 70B](llama70/scale.csv) | [Run larger backbones](../REPRODUCIBILITY.md#larger-backbones) |
| Optional Qwen2.5 14B example | [MMLU and CODAH](qwen/additional.csv) | [Run additional tasks](../REPRODUCIBILITY.md#additional-tasks-for-qwen25-14b) |
| Probe scale | [Llama 8B](llama/development.csv) | [Run development sweep](../REPRODUCIBILITY.md#probe-scale-on-development-questions) |

Average the task rows for each model and procedure with equal weight. The shared CoT file also contains the Self-Consistency means, so select the procedure before averaging. Group the probe sweep by scale before averaging over tasks. Differences in percentage points subtract the unrounded means. Relative improvement divides this difference by the Identity mean. The completion-token columns average the tokens generated across all calls per question, including candidates and intermediate drafts.

The state-count panel compares one and six states. The assignment panel compares learned, mismatched and shuffled head assignments at fixed gate values for each prefix. The head layout panel compares the learned and shuffled layouts across three procedures. Its Self-Refine rows overlap the assignment panel. The larger-backbone, assignment and layout panels use the same 1,000 questions. Keep these panels separate from the main results.

## Routing cost

[Forward and route-update times](llama/routing_cost.csv) are medians for Llama 3.1 8B on one A100 80 GB in BF16. At each prefix length, we alternate ungated and gated passes over the same input without KV reuse, discard two warm-ups and time 12 repeats with device synchronization. The gated pass uses precomputed scales on the final 16 positions. The overhead is `100 * (gated_ms / ungated_ms - 1)`. The separate `update_ms` column measures reading the last 16 positions, running the CPU probes and composing the next gates. End-to-end generation time depends on how often the controller updates and how the application handles the KV cache.

### Larger backbones

The 1,000-question comparison uses the same four tasks and three seeds as the shared comparison. It adds 100 questions each on QASC and ScienceQA-text. The first 200 questions per task are identical in both comparisons. Each task carries one quarter of the weight. The files named `scale.csv` give mean scores over the three seeds. See the individual draws for [Qwen3 32B](qwen32/scale_seeds.csv) and [Llama 70B](llama70/scale_seeds.csv).

### Shared Self-Consistency

For each backbone, `shared.csv` gives means over sampling seeds 42, 43 and 44. The adjacent `shared_seeds.csv` reports each seed separately. Every draw uses the same 200 questions per task. Completion tokens include all three candidates. Run `python scripts/summarize_results.py` from the repository root to compute the model means.

[Paired decisions](shared_votes.csv) count corrections and losses on QASC, ScienceQA-text and BoolQ. A pair is one question at one seed. Active means at least one routing update across the three candidates. [Reproduce the vote analysis](../REPRODUCIBILITY.md#when-routing-changes-the-vote).

### Single-call CoT

The [four-task comparison](../cot_transfer/README.md) reports two disjoint question sets. [Prompt effects on DROP](../cot_transfer/FORMAT.md) use the same extraction rule for both arms and both instructions.

### Open-answer scoring

The four-task gains below use identical Self-Consistency votes. Only the treatment of a repeated final-answer label varies. The main scores remove the second label once, across all methods and both open QA datasets. The final columns count repetitions and exact matches on DROP for Identity → LoTR. Each arm contains 200 questions evaluated at three seeds. Exact match uses the same normalized text as token F1 and requires a complete match.

| Backbone | Keep label (pp) | Remove label (pp) | Repetitions | Exact matches |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.1 8B | +1.92 | +2.10 | 67 → 71 | 65 → 96 |
| Qwen2.5 14B | -0.67 | -0.67 | 0 → 0 | 96 → 88 |
| Mixtral 8×7B | +1.29 | +1.29 | 0 → 0 | 0 → 0 |
| Qwen3 32B | +0.20 | +0.18 | 1 → 0 | 209 → 168 |
| Llama 3.1 70B | +0.47 | +2.26 | 41 → 133 | 233 → 276 |

At 70B both answers match the reference exactly on 184 pairs. Retaining the second label favors Identity on 49 of these pairs and LoTR on eight. For Mixtral, the median extracted answer spans 48 words with Identity and 24 with LoTR, so F1 measures partial overlap here.

After [running the shared panel](../REPRODUCIBILITY.md#shared-questions-across-backbones), add `--compare-labels` to `scripts/summarize_shared.py` for this comparison. On the full eight-procedure Llama 8B panel, the relative gain is 4.88% with the repeated label removed and 5.11% with it retained.
