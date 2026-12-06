#!/usr/bin/env bash
# Zero-shot baselines on the EventReasoner-24K validation set (4,000 questions, 4 per class).
# Input: one event image (native 640x480) per question; same direct-answer system prompt for all models,
# greedy decoding, max_tokens 1024, bf16, 4 GPU shards. Image settings are each model's official default
# (Qwen: native resolution; InternVL: default dynamic tiling; MiniCPM-V: default slicing).
# Scoring: score_nimagenet.py.
#
# Required environment:
#   VAL         validation jsonl from rendering/make_nimagenet_image_jsonl.py --mode eval
#   MODELS_DIR  directory holding the nine model folders listed in MODELS below (names = Hugging Face repo names)
#   OUT         output directory (resumable: models with an existing score file are skipped)
# Optional environment:
#   PY_MAIN     python of the main environment (default: python)
#   PY_TF4      python of the transformers-4.x / ms-swift-3.x environment used for MiniCPM-V-4_5 (default: python)
#   OVERLAY     directory with extra packages (decord, timm) put on PYTHONPATH for InternVL3.5 and MiniCPM-V
#   SMOKE=1     run only the first 8 questions of shard 0 per model (output in $OUT/smoke)
set -uo pipefail

S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${VAL:?validation jsonl}"; : "${MODELS_DIR:?model directory}"; : "${OUT:?output directory}"
PROMPT="${SYSTEM_PROMPT:-$S/../prompts/system_prompt.txt}"
PY_MAIN="${PY_MAIN:-python}"; PY_TF4="${PY_TF4:-python}"; OVERLAY="${OVERLAY:-}"
SMOKE="${SMOKE:-0}"
[ "$SMOKE" = 1 ] && OUT=$OUT/smoke
LOG=$OUT/logs
mkdir -p "$OUT" "$LOG"

# name|model_dir|env|overlay|extra_args
MODELS=(
  "Qwen3-VL-4B|Qwen3-VL-4B-Instruct|main|0|"
  "Qwen2.5-VL-3B|Qwen2.5-VL-3B-Instruct|main|0|"
  "Qwen2.5-VL-7B|Qwen2.5-VL-7B-Instruct|main|0|--gpu-mem 0.92"
  "Qwen3-VL-8B|Qwen3-VL-8B-Instruct|main|0|--gpu-mem 0.92"
  "InternVL3_5-4B|InternVL3_5-4B|main|1|"
  "InternVL3_5-8B|InternVL3_5-8B|main|1|--gpu-mem 0.92"
  "Qwen3.5-4B|Qwen3.5-4B|main|0|--no-thinking"
  "Qwen3.5-9B|Qwen3.5-9B|main|0|--no-thinking --gpu-mem 0.92"
  "MiniCPM-V-4_5|MiniCPM-V-4_5|tf4|1|--no-thinking --gpu-mem 0.92"
)

NSH=4; LIMIT_ARGS=(); SHARDS=(0 1 2 3)
if [ "$SMOKE" = 1 ]; then SHARDS=(0); LIMIT_ARGS=(--limit 8); fi

overall_rc=0
for spec in "${MODELS[@]}"; do
  IFS='|' read -r name model venv ovl extra <<<"$spec"
  if [ -f "$OUT/score_${name}.json" ]; then echo "[$name] scored, skip"; continue; fi
  [ -f "$MODELS_DIR/$model/config.json" ] || { echo "[$name] missing $MODELS_DIR/$model"; overall_rc=1; continue; }
  PY=$PY_MAIN; [ "$venv" = tf4 ] && PY=$PY_TF4
  echo "[$name] start $(date +%T) extra=$extra"
  t0=$(date +%s); pids=()
  for shard in "${SHARDS[@]}"; do
    (
      export CUDA_VISIBLE_DEVICES=$shard
      [ "$ovl" = 1 ] && [ -n "$OVERLAY" ] && export PYTHONPATH="$OVERLAY"
      $PY -u "$S/infer_baselines.py" --manifest "$VAL" --out "$OUT/val_${name}_shard${shard}.jsonl" \
        --shard "$shard" --num-shards "$NSH" --model "$MODELS_DIR/$model" --system-prompt-file "$PROMPT" \
        --temperature 0 --max-tokens 1024 --max-model-len 8192 "${LIMIT_ARGS[@]}" $extra
    ) > "$LOG/${name}-shard${shard}.out" 2>&1 &
    pids+=($!)
  done
  fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
  t1=$(date +%s)
  if [ "$fail" -ne 0 ]; then
    echo "[$name] FAILED (see $LOG)"; echo "$name infer_fail elapsed=$((t1-t0))s" >> "$OUT/run_meta.log"; overall_rc=1; continue
  fi
  $PY_MAIN "$S/score_nimagenet.py" --glob "$OUT/val_${name}_shard*.jsonl" \
    --out "$OUT/score_${name}.json" --rows "$OUT/scored_${name}.jsonl" > "$LOG/score-${name}.out" 2>&1 || overall_rc=1
  echo "$name ok elapsed=$((t1-t0))s" >> "$OUT/run_meta.log"
  echo "[$name] done in $((t1-t0))s"
done
echo "zeroshot_baselines_exit=$overall_rc"
exit "$overall_rc"
