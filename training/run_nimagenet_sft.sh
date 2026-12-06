#!/usr/bin/env bash
# EventReasoner-24K SFT from the Qwen3-VL-4B-Instruct base.
# LoRA r8/a16 on all linear layers (vision tower and aligner included), lr 5e-6 cosine, warmup 5%,
# per-device batch 4 x grad-accum 2 x 4 GPUs = 32 samples/update, direct-answer system prompt, seed 42.
#
# Required environment:
#   RUN_KIND      sanity (3 steps) or formal
#   MODEL         path of Qwen3-VL-4B-Instruct (HF: Qwen/Qwen3-VL-4B-Instruct)
#   DATASET       SFT jsonl from rendering/make_nimagenet_image_jsonl.py --mode sft
#   EXPECTED_ROWS row count guard (20000 for the full training set)
#   OUTPUT_DIR / LOG_FILE / STATUS_FILE   fresh paths
# Optional: EPOCHS (default 3), GPUS (default 0,1,2,3), SYSTEM_PROMPT (default prompts/system_prompt.txt)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${RUN_KIND:?sanity or formal}"
: "${MODEL:?path of the base model}"
: "${DATASET:?SFT jsonl from make_nimagenet_image_jsonl.py --mode sft}"
: "${EXPECTED_ROWS:?row count guard}"
: "${OUTPUT_DIR:?fresh output parent}"
: "${LOG_FILE:?fresh log path}"
: "${STATUS_FILE:?fresh status path}"
EPOCHS="${EPOCHS:-3}"
GPUS="${GPUS:-0,1,2,3}"
NPROC="$(awk -F, '{print NF}' <<< "$GPUS")"
SYSTEM_PROMPT="${SYSTEM_PROMPT:-$SCRIPT_DIR/../prompts/system_prompt.txt}"

case "$RUN_KIND" in
    sanity) SAVE_STEPS=2; MAX_STEPS_ARGS=(--max_steps 3) ;;
    formal) SAVE_STEPS=50; MAX_STEPS_ARGS=() ;;
    *) echo "RUN_KIND must be sanity or formal" >&2; exit 2 ;;
esac

for required in "$MODEL/config.json" "$DATASET" "$SYSTEM_PROMPT"; do
    [[ -f "$required" ]] || { echo "missing required file: $required" >&2; exit 2; }
done
[[ "$(wc -l < "$DATASET")" -eq "$EXPECTED_ROWS" ]] || { echo "dataset row count mismatch" >&2; exit 2; }
if [[ -e "$OUTPUT_DIR" || -e "$LOG_FILE" || -e "$STATUS_FILE" ]]; then
    echo "refusing to reuse output/log/status" >&2; exit 2
fi
mkdir -p "$OUTPUT_DIR" "$(dirname "$LOG_FILE")" "$(dirname "$STATUS_FILE")"
DATASET_SHA256="$(sha256sum "$DATASET" | awk '{print $1}')"

export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPUS"
export NPROC_PER_NODE="$NPROC"

set +e
swift sft \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --system "$SYSTEM_PROMPT" \
    --load_from_cache_file false \
    --split_dataset_ratio 0 \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --num_train_epochs "$EPOCHS" \
    "${MAX_STEPS_ARGS[@]}" \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --optim adamw_torch_fused \
    --weight_decay 0.1 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-8 \
    --max_grad_norm 1.0 \
    --seed 42 \
    --data_seed 42 \
    --save_strategy steps \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit 3 \
    --eval_strategy no \
    --logging_steps 1 \
    --output_dir "$OUTPUT_DIR" \
    --report_to tensorboard \
    --dataloader_num_workers 1 \
    --dataset_num_proc 4 \
    --max_length 8192 \
    --freeze_vit false \
    --freeze_aligner false \
    --gradient_checkpointing true \
    --vit_gradient_checkpointing true \
    --packing false \
    2>&1 | tee "$LOG_FILE"
rc="${PIPESTATUS[0]}"
set -e
run_dir="$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -type d -name 'v*-*' -print | head -1)"
last_ckpt="$(ls -d "$run_dir"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)"
{
    echo "sft_exit=$rc"
    echo "run_kind=$RUN_KIND"
    echo "dataset=$DATASET"
    echo "dataset_sha256=$DATASET_SHA256"
    echo "epochs=$EPOCHS"
    echo "gpus=$GPUS"
    echo "run_dir=$run_dir"
    echo "last_checkpoint=$last_ckpt"
} | tee "$STATUS_FILE"
exit "$rc"
