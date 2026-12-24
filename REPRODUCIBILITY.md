# Reproducing LoTR

All commands run from the repository root in Bash. Follow the [installation and single-example walkthrough](README.md#quick-start) first. The examples write to new output paths. Choose a new directory for each run. Simultaneous runs need separate devices and output directories.

| Goal | Start here | Summarize the bundled scores |
|---|---|---|
| Eight procedures on Llama 8B | [Main panels](#main-panels) | `python scripts/summarize_results.py` |
| Five models, three strategies | [Greedy CoT](cot_transfer/README.md) · [Plan-and-Solve](plan_transfer/README.md) · [Self-Consistency](#shared-questions-across-backbones) | `python cot_transfer/summarize.py` |
| Planning versus execution | [Compare plans](plan_transfer/README.md#comparing-plans) | `python plan_transfer/summarize.py` |
| Train or load a controller | [Training](#training-a-controller) · [Checkpoints](README.md#bundled-controllers) | [Controller checks](scripts/verify_artifacts.py) |

## Setup

The [tested versions](requirements-tested.txt) include the data loader and test suite. The generation examples use a single CUDA device per model. Generation recomputes the full prefix with the past head gates preserved. Long trajectories, tree search and template training can require substantially more memory than the weights alone. Use a smaller evaluation limit when testing an installation. The [CPU walkthrough](scripts/smoke_train.py) requires no download.

```bash
python -m pip install -e '.[data,dev]'
python scripts/verify_artifacts.py
python -m pytest
python scripts/smoke_train.py
```

Use the model keys and precision settings in [models.yaml](configs/models.yaml). Model access and data sources are listed [here](docs/SOURCES.md). Each runner loads the model and tokenizer from the same pinned revision. To work offline, download that revision and pass its directory via `--checkpoint`. Keep the tokenizer configuration and chat template with the weights for collection, compilation and evaluation. The example scripts expect the bundled controller directories under artifacts/.

### Choosing a model

The panel and CoT runners take the short name. The single-procedure runner and Plan-and-Solve script take the model key. For training a controller, see the [Llama 8B example](#training-a-controller).

| Backbone | Short name | Model key |
|---|---|---|
| Llama 3.1 8B Instruct | `llama` | `llama_3_1_8b` |
| Qwen2.5 14B Instruct | `qwen` | `qwen_2_5_14b` |
| Mixtral 8×7B Instruct v0.1 | `mixtral` | `mixtral_8x7b` |
| Qwen3 32B | `qwen32` | `qwen32` |
| Llama 3.1 70B Instruct | `llama70` | `llama70` |

## Preparing data

The preparation script downloads the upstream split, checks the normalized items and restores the order used for evaluation. The panel controls both the question list and the source split. Use an existing normalized JSONL with --source for offline work. Download sizes can be large, particularly for NarrativeQA.

```bash
for task in boolq drop scienceqa_text; do
  python scripts/prepare_data.py --panel llama --dataset "$task" --output "data/states/$task.jsonl"
done
```

For custom tasks, pass the normalized file directly to scripts/run_paradigm.py. Each line contains a stable id, question and answer. Multiple-choice items need an ordered choices list and a single letter as the answer. The dataset key selects the scoring type through [paper_panels.yaml](configs/paper_panels.yaml).

```json
{"id":"example-1","question":"Which value is even?","choices":["3","4","7","9"],"answer":"B"}
```

## State-count comparison

Use the three data files prepared above. The runner loads the independent one-state and six-state controllers in turn, alongside a matched Identity baseline. The full comparison uses 36 runs. Add --plan to print the run list without loading a model.

```bash
python scripts/run_panel.py --model llama --suite states \
  --data-dir data/states --output-dir runs/states
```

The resulting summary.json reports one macro per arm. Compare its cell scores with [the 12 matched combinations](results/llama/state_count.csv). Score columns in this CSV use a 0–100 scale. Equal weighting across tasks and procedures gives 54.299, 54.363 and 57.313 for Identity, one state and six states.

## Probe scale on development questions

Use the Llama 8B controller and CoT to reproduce [the scale sweep](results/llama/development.csv). The four development subsets are separate from the Llama evaluation. Average the four accuracy differences equally at each scale. The main runs use the checkpoint default of 0.50.

```bash
mkdir -p runs/development
for task in boolq folio gsm8k mmlu; do
  python scripts/prepare_data.py --panel development --dataset "$task" --output "data/development/$task.jsonl"
  args=(--model-key llama_3_1_8b --paradigm chain_of_thought --dataset "$task" --data "data/development/$task.jsonl")
  python scripts/run_paradigm.py "${args[@]}" --identity --output "runs/development/$task-identity.jsonl"
  for beta in 0.20 0.35 0.45 0.50 0.65 0.80; do
    python scripts/run_paradigm.py "${args[@]}" --probe-scale "$beta" --output "runs/development/$task-$beta.jsonl"
  done
done
```

## Main panels

On Llama 8B, Self-Consistency uses first mentions on BoolQ, MMLU and FOLIO. QASC uses an eight-choice parser. The remaining primary tasks use the tail-first rule where applicable. The voting rule is fixed for both arms before final scoring. The [shared](#shared-questions-across-backbones) and [head-layout](#state-and-head-assignment) experiments specify their own vote settings.

| Model flag | Main panel |
|---|---|
| llama | 8 procedures × 8 tasks |
| qwen | Self-Refine on 6 tasks |
| mixtral | Chain-of-thought on 4 tasks |

```bash
for task in boolq mmlu qasc scienceqa_text codah hellaswag; do
  python scripts/prepare_data.py --panel qwen --dataset "$task" --output "data/qwen/$task.jsonl"
done
python scripts/run_panel.py --model qwen --suite main --data-dir data/qwen --output-dir runs/qwen-main
```

The Qwen 14B comparison here includes four 100-question subsets used in task screening. To compare all five backbones on the same questions, use the [shared evaluation](#shared-questions-across-backbones).

For Llama, prepare boolq, drop, humaneval, qasc, scienceqa_text, mmlu, narrativeqa and folio with --panel llama. For Mixtral, prepare codah, drop, humaneval and qasc with --panel mixtral. Use --plan to review the work. To execute the Llama and Mixtral commands below, replace --plan with --allow-code-execution inside the isolated environment described next.

For DROP, compute token F1 against the first annotated span. For NarrativeQA, the input is a document summary and the target is the first reference answer. We remove one repeated final-answer label from the selected line before computing token F1 on either dataset. For example, `Final answer: The final answer is 19.` yields `19.`. The remaining text stays intact. Voting and selection precede this step. To retain the second label for comparison, pass `--legacy-open` to `scripts/score_predictions.py`.

Search uses the same 3,200-token budget for expansion and judging in both arms. The number of calls can vary with response length. For the main Llama table, average completion tokens per question within each task and procedure, then average the 64 means equally.

**HumanEval executes generated Python.** Run it inside a disposable isolated environment with no secrets, no network and explicit resource limits. Download models and benchmarks before isolating the runtime. Pass --allow-code-execution only inside that environment. The Python subprocess alone provides no sandbox. Rescoring saved HumanEval records also requires --data pointing to the matching question and test file.

```bash
python scripts/run_panel.py --model llama --suite main --data-dir data/llama \
  --output-dir runs/llama-main --plan
python scripts/run_panel.py --model mixtral --suite main --data-dir data/mixtral \
  --output-dir runs/mixtral-main --plan
```

**QASC** uses all eight choices in the prompt, vote and final answer parser. Scores from runs requesting only A–E are not comparable. Do not merge such records. Candidate selection and final scoring are separate. See [scoring and interpretation](#scoring-and-interpretation) for the task metrics.

## Mixtral across procedures

Use one Mixtral 8×7B controller for both runs. The two suites share CODAH (250 questions), DROP (250), HumanEval (50) and QASC (250). The main suite uses chain-of-thought. Self-Consistency draws three candidates with a temperature of 0.7 and up to 384 tokens each. Each suite compares Identity and LoTR at its own call budget.

Prepare the inputs and download the backbone before isolating the evaluation environment.

```bash
for task in codah drop humaneval qasc; do
  python scripts/prepare_data.py --panel mixtral --dataset "$task" --output "data/mixtral/$task.jsonl"
done
```

Both suites execute generated Python. Run the following commands only in the isolated environment described above, with a local copy of the backbone. Use --plan in place of --allow-code-execution to inspect the runs without evaluating code.

```bash
for suite in main consistency; do
  python scripts/run_panel.py --model mixtral --suite "$suite" \
    --data-dir data/mixtral --output-dir "runs/mixtral-$suite" \
    --checkpoint models/Mixtral-8x7B-Instruct-v0.1 --allow-code-execution
done
```

Compare each output directory's summary.json against [chain-of-thought](results/mixtral/main.csv) or [Self-Consistency](results/mixtral/consistency.csv). Compute each mean separately over the same four tasks.

## Cross-backbone results

Run `python cot_transfer/summarize.py` from the repository root. The Table 4 block reports differences in percentage points for mean accuracy, DROP F1 and the four-task mean. The [three-seed SC evaluation](#shared-questions-across-backbones) and [Plan-and-Solve](plan_transfer/README.md) use the first of the [two greedy CoT sets](cot_transfer/README.md).

Figure 1 reports percentage changes from Identity. The center panel averages each task over eight procedures before computing changes in score and completion tokens. For the right panel, take each model’s four-task mean in each arm, averaging the two CoT sets or three SC seeds first. Divide the score difference by that model’s Identity mean and multiply by 100. Read `all_five` for the equal-weight mean of the five relative gains and `llama70` for the 70B markers. The separate `transfer` row covers the four models beyond Llama 8B.

## Shared questions across backbones

Each model answers the same 200 questions per task on QASC, ScienceQA-text, BoolQ and DROP. Run this suite to compare Self-Consistency with and without routing. For each question, both arms draw three candidates at temperature 0.7 with up to 384 tokens per candidate. The earliest candidate breaks a voting tie. The five models use the same voting rules, including first mentions on BoolQ and ScienceQA-text and all eight options on QASC. Final scoring uses accuracy or DROP answer F1. Average each task over three sampling seeds, then weight the four tasks equally. Count wins, ties and losses using the unrounded task means. Sum completion tokens over all three candidates for each question and average across questions and seeds. The percentage change is 100 × (LoTR mean / Identity mean − 1).

Prepare the four files once. The shared and scale panels use the same 200 BoolQ questions, disjoint from both the controller development pool and the 128-question calibration split. The main panels use their own question lists. The data loader checks the ordered IDs, questions, answers and option order against the split manifest. If you already have the scale files, add `--source "data/scale/$task.jsonl"` to the preparation command.

```bash
for task in qasc scienceqa_text boolq drop; do
  python scripts/prepare_data.py --panel shared --dataset "$task" --output "data/shared/$task.jsonl"
done
model=qwen
for seed in 42 43 44; do
  python scripts/run_panel.py --model "$model" --suite shared --data-dir data/shared \
    --sampling-seed "$seed" --output-dir "runs/shared/$model/$seed"
done
python scripts/summarize_shared.py --model "$model" --runs "runs/shared/$model" \
  --csv "runs/shared/$model/shared_seeds.csv"
```

To reproduce the [answer-format comparison](results/README.md#open-answer-scoring) on the same predictions, run

```bash
python scripts/summarize_shared.py --model "$model" --runs "runs/shared/$model" --compare-labels
```

For another model, set `model` to `llama`, `mixtral`, `qwen32` or `llama70`. Install the quantization extra for Mixtral. Each run uses one device and the controller for the selected model. To inspect the eight cells without loading the backbone, append `--plan`. Use `--checkpoint` to select a local copy of that backbone.

Use `--model llama --suite shared` for the Llama 8B Self-Consistency result in Table 4. The runner selects the common question lists and vote rules. For a single run, omit `--sampling-seed` to use seed 42. Pass `--shared-sc` and the same `--sampling-seed` to both arms when calling `run_paradigm.py` directly. The eight-procedure Llama panel keeps its own lists and voting defaults.

The [1,000-question panel](#larger-backbones) adds 100 questions each on QASC and ScienceQA-text to the same 800 questions at each seed. The Mixtral procedure comparison uses a separate set with CODAH and HumanEval. Its 800 questions serve a different comparison. Keep the output directories separate.

### Does the gain require a vote?

[Run single-call CoT](cot_transfer/README.md) on the shared and replication sets. For DROP, compare the [two answer instructions](cot_transfer/FORMAT.md).

### When routing changes the vote

After running the three shared Self-Consistency seeds for both Qwen models, compare their paired decisions with the following command.

```bash
python scripts/analyze_votes.py --runs runs/shared --models qwen qwen32
```

For the complete table, run all five backbones and omit `--models`. The script groups decisions by agreement among the three Identity votes and reports the subset with a routing update on every selected model. Each model has 1,800 paired decisions over three seeds on the same 600 questions. The binary counts use QASC, ScienceQA-text and BoolQ. DROP retains its continuous F1 score in the four-task means. See the [paired decisions](results/shared_votes.csv).

### Additional tasks for Qwen2.5 14B

<details>
<summary>Optional example on MMLU and CODAH outside the four-task comparison</summary>

Use the first 200 questions in the MMLU and CODAH lists below. The panel names select question lists. Both tasks use the Qwen2.5 14B checkpoint, its original controller and three-candidate Self-Consistency. Candidate voting reads the final answer first. Keep these scores separate from the four shared tasks.

```bash
python scripts/prepare_data.py --panel qwen --dataset mmlu --output data/extra/mmlu.jsonl
python scripts/prepare_data.py --panel mixtral --dataset codah --output data/extra/codah.jsonl
for seed in 42 43 44; do
  for task in mmlu codah; do
    for arm in identity lotr; do
      flag=""
      if [ "$arm" = identity ]; then flag="--identity"; fi
      python scripts/run_paradigm.py --model-key qwen_2_5_14b --paradigm self_consistency \
        --dataset "$task" --data "data/extra/$task.jsonl" --limit 200 --shared-sc \
        --sampling-seed "$seed" $flag --output "runs/extra/qwen/$seed/$task-self_consistency-$arm.jsonl"
    done
  done
done
python scripts/summarize_shared.py --model qwen --qwen-extra --runs runs/extra/qwen \
  --csv runs/extra/qwen/shared_seeds.csv
python scripts/analyze_votes.py --models qwen --qwen-extra --runs runs/extra
```

Each task contributes 600 pairs of final answers from 200 questions at three seeds. A correction changes a wrong answer to a correct one. A loss changes a correct answer to a wrong one.

</details>

## Larger backbones

The scale panel compares Identity and LoTR on the same 1,000 questions for each backbone. Both use three candidates per problem, a temperature of 0.7 and up to 384 generated tokens per candidate. Qwen3 runs with thinking mode disabled. The probe scale is 0.50 for both controllers. Qwen3 uses six states and Llama 70B uses five. Use the supplied controllers for this panel. The training example below describes the primary panel.

```bash
for task in qasc scienceqa_text boolq drop; do
  python scripts/prepare_data.py --panel scale --dataset "$task" --output "data/scale/$task.jsonl"
done
for model in qwen32 llama70; do
  for seed in 42 43 44; do
    python scripts/run_panel.py --suite scale --model "$model" --data-dir data/scale \
      --sampling-seed "$seed" --output-dir "runs/scale/$model/$seed"
  done
  python scripts/summarize_shared.py --scale --model "$model" --runs "runs/scale/$model" \
    --csv "runs/scale/$model/scale_seeds.csv"
done
```

Each evaluation loads one BF16 backbone on a single device. Allow room for activations in addition to model weights. Use `--plan` to list the eight runs per model. For a short trial, use `scripts/run_paradigm.py` with the corresponding model key, `--paradigm self_consistency` and `--limit 1`. On BoolQ and ScienceQA-text, candidate voting uses first mentions. QASC uses A–H throughout. The selected answer is scored with the same final scorer as the main panel. Average the four task scores equally within a seed, then average the three seeds. The first 200 questions of each task match the shared panel exactly, so the two panels overlap. Omitting `--sampling-seed` runs seed 42.

## State and head assignment

Use the same four data files as the scale panel. With Llama 3.1 8B, run Self-Refine with Identity and three assignments of the six-state controller.

```bash
python scripts/run_panel.py --model llama --suite matching --data-dir data/scale --output-dir runs/matching
```

For each prefix and layer, `matched` uses the learned assignment. To construct `mismatch`, permute the state templates, rank heads by the resulting gate values and redistribute the original sorted gate values in that order. The `shuffle` control randomly reassigns those original values among heads. Both controls preserve the post-clipping values at a given prefix. Generated prefixes can subsequently diverge. Compare the macro scores of matched and mismatched routing to isolate the effect of the assignment. The control seed is 17.

To isolate head placement across three procedures, compare the learned layout to the same gates permuted within layers. This panel uses the 1,000 questions above and runs two arms for each task and procedure. Self-Consistency uses three candidates and the tail-first vote rule for BoolQ and ScienceQA-text. QASC uses all eight labels.

```bash
python scripts/run_panel.py --model llama --suite layout --data-dir data/scale --output-dir runs/layout
```

In `summary.json`, the reference is `shuffle`. The `matched` row reports the learned layout's advantage in percentage points. To rescore the saved predictions, run `python scripts/score_predictions.py runs/layout/*.jsonl --reference shuffle`. The [12 cells](results/llama/layout.csv) include the same four Self-Refine pairs as the matching panel. Count those pairs once when averaging across the three procedures.

## Training a controller

The compilation bank spans GSM8K, MMLU, FOLIO and HotpotQA. Each contributes 200 questions per procedure. Generating all 6,400 trajectories and extracting readouts is expensive. Use the precomputed controllers for inference, or start with the small offline example above.

```bash
for task in gsm8k mmlu folio hotpotqa; do
  python scripts/prepare_data.py --dataset "$task" --panel compilation --output "data/train/$task.jsonl"
done
python scripts/run_panel.py --suite compile --model llama --data-dir data/train --output-dir work/traces
python scripts/extract_readouts.py --trajectories work/traces/bank.jsonl \
  --model-key llama_3_1_8b --output-prefix work/readouts
python scripts/compile_artifact.py --readouts work/readouts \
  --model-key llama_3_1_8b --output work/controller
python scripts/run_paradigm.py --model-key llama_3_1_8b --artifact work/controller \
  --data data/states/boolq.jsonl --dataset boolq --paradigm vanilla --limit 2 \
  --output runs/refit/lotr.jsonl
```

The compilation suite restores the same problem order for each strategy. For the multi-state Llama 8B fit, all sentences from a trajectory stay together during probe validation. The same question can occur under another strategy. This split measures how well the probes recover the assigned states within the compilation bank. The one-state fit uses a sentence split. To reproduce the evaluation with a fixed fit, load the bundled controller. Fresh sampling and numerical differences can change the fitted states.

You can start from your own tokenized [trajectory bank](configs/trajectory_schema.json). Supply both successful and unsuccessful examples for every state. Keep all prompt and completion token IDs in generation order. The extraction script writes memory-mapped layer readouts, final-layer features, a model description and sentence records under one prefix. Keep these files together. The compiler reads [method.yaml](configs/method.yaml). For a one-state fit, make a copy with num_states set to 1 and pass the copy via --config. Keep new artifacts outside the bundled directories.

## How compilation works

These settings describe the primary six-state recipe. For the 32B and 70B evaluations, load the bundled [scale controllers](artifacts/scale/). The 70B controller uses five states. The example training bank above is for the main study.

| Stage | Specification |
|---|---|
| Sentences | split at the first tokens of `"\n"`, `"."`, `".\n"`; a span includes its delimiter; tokens after the last delimiter are not a sentence |
| Readouts | mean hidden state of every layer over the sentence span (`hidden_states[l + 1]`; the last layer is the final-norm output) |
| State basis | correct trajectories only; standardize, PCA-3 (fitted on a seeded ≤32k subset), row-normalize; K-means initialization on the subset, then 12 shuffled mini-batch passes; K = 6, seed 42 |
| Soft targets | α* = 0.85 · softmax(−‖r̃ − c_k‖² / 2τ²) + 0.15 · one-hot, τ = 1 |
| Probes | one linear sigmoid probe per routed layer (3 … L−1), BCE on soft targets, AdamW lr 1e-2, wd 1e-4, 30 epochs, batch 256; per-layer checkpoint with the lowest BCE on a seeded 10% split by trajectory within each dataset and strategy for the multi-state Llama 8B fit |
| Template pools | every sentence is assigned to the argmax state of the final-layer probe; trajectories are visited in a seeded order (seed 42); the first 64 correct and 64 incorrect sentences of each state enter its pools |
| Template objective | per state, optimize gate logits θ ∈ ℝ^{L×H} (init 3.0, layers 0–2 fixed to 1) with Adam (lr 0.05, 80 steps): −ℓ̄(correct) + 0.3 · ℓ̄(incorrect) + 0.3 · mean(1 − σ(θ))², 12 + 12 sentences per step (seed 0), batch 4 |

`ℓ̄` is the token-averaged teacher-forced log-likelihood of a sentence's token
prefix (the prompt, the preceding reasoning, and the sentence) under the gated
backbone. As in the code that produced the paper's artifacts, the prefix is
truncated to its first 160 tokens and prefixes shorter than 8 tokens are
skipped (`template_fitting.max_tokens` / `min_tokens`).

## Online routing

| Item | Specification |
|---|---|
| Gate location | concatenated head outputs, immediately before `o_proj` |
| Update trigger | a delimiter token closing a sentence of ≥ 6 tokens, ≥ 2 tokens after the previous update, at most 8 updates per generation call |
| Readout | mean hidden state of each routed layer over the closed sentence (delimiter excluded) |
| Mixture | independent sigmoid activations σ(β · logits); β = 0.25 for Qwen2.5 14B and 0.50 for Llama 8B, Mixtral, Qwen3 32B and Llama 70B |
| Gates | Σ_k q_k M_k, clipped to [0, 1]; layers 0–2 stay at 1 |
| Causality | a new route applies from the boundary position on; earlier positions keep their gates; no key–value cache |

## Scoring and interpretation

Use scripts/score_predictions.py with the record files for one complete comparison. It requires identical IDs, gold answers, seeds, inputs and decoding settings within each matched set. Use --single-arm for a single run. A record stores the unrounded per-item score on a 0–1 scale, the returned answer, completion counts, and the segments needed for training. Summary scores are percentages. Answer F1 applies to DROP and NarrativeQA, executable pass rate to HumanEval, and accuracy to the remaining tasks.

For multiple-choice scoring, provide the actual option count. A single letter on the last nonempty line takes precedence, including a letter inside common formatting marks. A labelled option such as `B. future tense` is accepted as a direct reply or immediately after an answer cue. The scorer then looks for an explicit answer declaration and falls back to the task parser when the response has no such commitment. An out-of-range final label earns zero. Use the same rule for every method. Scoring a stored completion does not repeat the candidate vote.

Average item scores inside each cell first. Then weight tasks and procedures equally. For a baseline score I and routed score R on a 0–100 scale, the absolute gain in points is R − I. The relative gain in percent is 100 × (R − I) / I.

The per-problem random seed comes from the item ID and the base seed in [paradigms.yaml](configs/paradigms.yaml). Retain IDs when preparing data. For paired runs, use the same GPU type, precision and software versions in both arms. Even with fixed seeds, differences in sampling or reduced-precision arithmetic can change individual completions. For a reference GPU setup, use PyTorch 2.8.0 with CUDA 12.6, Transformers 4.57.1, Accelerate 1.11.0 and bitsandbytes 0.49.2 for four-bit inference. Recompilation also depends on the generated trajectory bank. The bundled controllers fix all learned parameters.
