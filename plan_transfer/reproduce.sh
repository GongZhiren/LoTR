#!/usr/bin/env bash
# Run from the LoTR repository root with the evaluation environment active.
set -euo pipefail
model="${1:?choose llama_3_1_8b, mixtral_8x7b, qwen_2_5_14b, qwen32 or llama70}"
case "$model" in llama_3_1_8b|mixtral_8x7b|qwen_2_5_14b|qwen32|llama70) ;; *) echo "Unknown model" >&2; exit 2;; esac
out="${2:-runs/plan_and_solve/$model}"
test -f configs/splits.json
test ! -e "$out"
mkdir -p "$out"
flags=()
if test -n "${CHECKPOINT:-}"; then flags+=(--checkpoint "$CHECKPOINT");fi
files=()
for d in qasc scienceqa_text boolq drop; do
 data="$out/$d.jsonl"
 options=()
 if test -n "${DATA_SOURCE:-}"; then options+=(--source "$DATA_SOURCE/$d.jsonl");fi
 python scripts/prepare_data.py --panel shared --dataset "$d" --output "$data" "${options[@]}"
 for arm in identity lotr; do
  ctrl=()
  if test "$arm" = identity;then ctrl+=(--identity);fi
  f="$out/$d-$arm.jsonl";files+=("$f")
  args=(python scripts/run_paradigm.py --model-key "$model" --paradigm plan_and_solve --dataset "$d" --data "$data" --output "$f" "${flags[@]}" "${ctrl[@]}")
  if test "${PLAN_ONLY:-0}" = 1;then printf '%q ' "${args[@]}";echo;else "${args[@]}";fi
 done
done
args=(python scripts/score_predictions.py "${files[@]}" --json-out "$out/scores.json")
if test "${PLAN_ONLY:-0}" = 1;then printf '%q ' "${args[@]}";echo;else "${args[@]}";fi
