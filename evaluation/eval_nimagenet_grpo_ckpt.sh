#!/usr/bin/env bash
# Evaluate a model on EventReasoner-24K: (optional) LoRA merge -> greedy inference -> scoring.
#
#   BASE=<base model dir> [SFT_LORA=<sft checkpoint>] [GRPO_LORA=<grpo checkpoint>] \
#   DATA=<val jsonl from make_nimagenet_image_jsonl.py --mode eval> OUT=<fresh output dir> \
#   bash evaluation/eval_nimagenet_grpo_ckpt.sh
#
# Model under test:
#   SFT_LORA and GRPO_LORA   BASE + SFT merged, then GRPO merged on top (the full pipeline)
#   GRPO_LORA only           BASE + GRPO merged (RL without SFT)
#   SFT_LORA only            BASE + SFT merged
#   neither                  BASE as is
# Inference: ms-swift VllmEngine via infer_baselines.py, greedy (temperature 0), max_tokens 1024,
# max_model_len 8192, sharded over the GPUs in GPUS (default 0,1,2,3), then score_nimagenet.py.
# Optional: SYSTEM_PROMPT (default prompts/system_prompt.txt), MERGED_ROOT (where merged models are written,
# default $OUT/merged; an existing directory is reused).
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$S/.." && pwd)"
: "${BASE:?base model directory}"; : "${DATA:?evaluation jsonl}"; : "${OUT:?fresh output directory}"
SFT_LORA="${SFT_LORA:-}"; GRPO_LORA="${GRPO_LORA:-}"
SYS="${SYSTEM_PROMPT:-$REPO/prompts/system_prompt.txt}"
GPUS="${GPUS:-0,1,2,3}"
MERGED_ROOT="${MERGED_ROOT:-$OUT/merged}"
[[ -e $OUT ]] && { echo "refuse reuse $OUT" >&2; exit 2; }
mkdir -p "$OUT/logs"

MODEL="$BASE"
if [[ -n $SFT_LORA ]]; then
  MODEL="$MERGED_ROOT/sft_merged"
  [[ -e $MODEL ]] || bash "$REPO/scripts/merge_lora.sh" "$BASE" "$SFT_LORA" "$MODEL" > "$OUT/logs/merge_sft.log" 2>&1
fi
if [[ -n $GRPO_LORA ]]; then
  PARENT="$MODEL"
  MODEL="$MERGED_ROOT/grpo_merged"
  [[ -e $MODEL ]] || bash "$REPO/scripts/merge_lora.sh" "$PARENT" "$GRPO_LORA" "$MODEL" > "$OUT/logs/merge_grpo.log" 2>&1
fi

IFS=, read -r -a GPU_LIST <<< "$GPUS"
NSH=${#GPU_LIST[@]}
pids=()
for i in "${!GPU_LIST[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} python -u "$S/infer_baselines.py" --manifest "$DATA" --out "$OUT/val_shard$i.jsonl" --shard "$i" \
    --num-shards "$NSH" --model "$MODEL" --model-type qwen3_vl --system-prompt-file "$SYS" --temperature 0 --max-tokens 1024 \
    --max-model-len 8192 > "$OUT/logs/shard$i.out" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
python "$S/score_nimagenet.py" --glob "$OUT/val_shard*.jsonl" --out "$OUT/score.json" --rows "$OUT/scored.jsonl"
echo "base=$BASE sft_lora=${SFT_LORA:-none} grpo_lora=${GRPO_LORA:-none}" > "$OUT/meta.txt"
