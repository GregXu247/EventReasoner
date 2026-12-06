#!/usr/bin/env bash
# EventReasoner-24K GRPO (direct-answer prompt; reward = class-name correctness 0/1 only).
# Hyper-parameters: LoRA r8/a16, lr 2e-6 constant_with_warmup (100 steps), 4 GPUs x per-device batch 2 x
# grad-accum 4, 8 generations per prompt, temperature 1.0 / top_p 0.85, beta 0.04, completion length 1024,
# vLLM colocate, vision tower and aligner frozen.
#
# Usage: RUN_KIND=sanity|formal MODEL=<merged SFT model> DATASET=<grpo jsonl> SWIFT_REPO=<ms-swift clone> \
#        bash run_nimagenet_grpo.sh
# Required environment:
#   RUN_KIND   sanity (3 steps) or formal (MAX_STEPS, default 30000)
#   MODEL      GRPO starting point = base model with the SFT LoRA merged (scripts/merge_lora.sh)
#   DATASET    jsonl from rendering/make_nimagenet_image_jsonl.py --mode eval (20000 rows)
#   SWIFT_REPO ms-swift source checkout used for training (see ENVIRONMENT.md for the commit)
# Optional: MAX_STEPS, RESUME_FROM=<checkpoint dir>, RUN_TAG, OUTPUT_ROOT (default outputs/grpo),
#   LOG_ROOT (default logs), GPUS (default 0,1,2,3), VLLM_GPU_MEM_UTIL (default 0.53),
#   EXPECTED_ROWS (default 20000), NIMAGENET_REWARD=strict, CHECK_GPU_IDLE=1 (abort if a GPU is busy)
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_KIND="${RUN_KIND:?RUN_KIND=sanity|formal}"
case "$RUN_KIND" in
    sanity) STEPS=3 ;;
    formal) STEPS="${MAX_STEPS:-30000}" ;;   # 20,000 questions / 4 per step = 5,000 steps per epoch
    *) echo "RUN_KIND must be sanity or formal" >&2; exit 2 ;;
esac
: "${MODEL:?merged SFT model directory}"
: "${DATASET:?GRPO jsonl}"
: "${SWIFT_REPO:?ms-swift source checkout}"
GPUS="${GPUS:-0,1,2,3}"
NPROC="$(awk -F, '{print NF}' <<< "$GPUS")"
TAG="${RUN_KIND}${RUN_TAG:+_$RUN_TAG}"
OUTPUT_DIR="${OUTPUT_ROOT:-outputs/grpo}/$TAG"
LOG_FILE="${LOG_ROOT:-logs}/nimagenet-grpo-$TAG.log"
SYS="${SYSTEM_PROMPT:-$S/../prompts/system_prompt.txt}"
REWARDS=(--reward_funcs nimagenet_classname --reward_weights 1)
[[ ! -e $OUTPUT_DIR && ! -e $LOG_FILE ]] || { echo "refuse overwrite: $OUTPUT_DIR / $LOG_FILE" >&2; exit 1; }
[[ "$(wc -l < "$DATASET")" -eq "${EXPECTED_ROWS:-20000}" ]] || { echo "dataset row count mismatch" >&2; exit 2; }
for f in "$MODEL/config.json" "$SYS"; do [[ -f $f ]] || { echo "missing $f" >&2; exit 2; }; done
[[ -d $SWIFT_REPO/swift ]] || { echo "SWIFT_REPO is not an ms-swift checkout: $SWIFT_REPO" >&2; exit 2; }
SWIFT_REPO="$(cd "$SWIFT_REPO" && pwd)"
MODEL="$(cd "$MODEL" && pwd)"; DATASET="$(cd "$(dirname "$DATASET")" && pwd)/$(basename "$DATASET")"
OUTPUT_DIR="$(mkdir -p "$(dirname "$OUTPUT_DIR")" && cd "$(dirname "$OUTPUT_DIR")" && pwd)/$(basename "$OUTPUT_DIR")"
mkdir -p "$(dirname "$LOG_FILE")"; LOG_FILE="$(cd "$(dirname "$LOG_FILE")" && pwd)/$(basename "$LOG_FILE")"
STATUS_FILE=${LOG_FILE%.log}.status

# Optional check: every selected GPU must be (almost) idle.
if [[ "${CHECK_GPU_IDLE:-0}" == 1 ]]; then
    python3 - "$GPUS" <<'PY'
import subprocess, sys
ids = set(sys.argv[1].split(","))
rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True).splitlines()
busy = [r for r in rows if r.split(",")[0].strip() in ids and int(r.split(",")[1]) >= 1000]
assert not busy, f"GPUs not idle: {busy}"
PY
fi

RESUME_ARGS=()
if [[ -n "${RESUME_FROM:-}" ]]; then
    RESUME_FROM="$(cd "$RESUME_FROM" && pwd)"; RESUME_ARGS=(--resume_from_checkpoint "$RESUME_FROM")
fi
mkdir -p "$OUTPUT_DIR"
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="$GPUS" NPROC_PER_NODE="$NPROC"
export PIN_RANK_DEVICE=1 PYTHONPATH="$S/rank_device_pin:$S:$SWIFT_REPO:${PYTHONPATH:-}"
cd "$SWIFT_REPO"
set +e
swift rlhf \
    --rlhf_type grpo --model "$MODEL" --model_type qwen3_vl --dataset "$DATASET" \
    --external_plugins "$S/nimagenet_reward_plugin.py" \
    "${REWARDS[@]}" \
    --system "$SYS" \
    --data_seed 42 --seed 42 --load_args false --load_from_cache_file false \
    --loss_type grpo --scale_rewards group --beta 0.04 --epsilon 0.2 --num_iterations 1 \
    --tuner_type lora --lora_rank 8 --lora_alpha 16 --lora_dropout 0.05 --lora_bias none --use_rslora false \
    --target_modules all-linear --torch_dtype bfloat16 --attn_impl sdpa \
    --optim adamw_torch_fused --adam_beta1 0.9 --adam_beta2 0.95 --adam_epsilon 1e-8 --weight_decay 0.1 --max_grad_norm 1.0 \
    --learning_rate 2e-6 --lr_scheduler_type constant_with_warmup --warmup_steps 100 \
    --num_train_epochs 100 --max_steps "$STEPS" \
    --per_device_train_batch_size 2 --gradient_accumulation_steps 4 --num_generations 8 \
    --dataset_shuffle true --ignore_data_skip false \
    --save_strategy steps --save_steps 100 --save_total_limit 0 --save_only_model false \
    --eval_strategy no --logging_steps 1 --logging_nan_inf_filter false \
    --output_dir "$OUTPUT_DIR" --report_to tensorboard \
    --dataloader_num_workers 1 --dataset_num_proc 4 \
    --max_length 8192 --max_completion_length 1024 --temperature 1.0 --top_p 0.85 --log_completions true \
    --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization "${VLLM_GPU_MEM_UTIL:-0.53}" --sleep_level 1 \
    --vllm_max_model_len 8192 --vllm_enforce_eager false --vllm_max_num_seqs 8 --vllm_mm_processor_cache_gb 0 \
    --freeze_vit true --freeze_aligner true --gradient_checkpointing true --vit_gradient_checkpointing false \
    ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
    2>&1 | tee "$LOG_FILE"
rc=${PIPESTATUS[0]}
set -e
{ echo "nimagenet_grpo_exit=$rc"; echo "model=$MODEL"; echo "dataset_sha256=$(sha256sum "$DATASET" | cut -c1-16)"; echo "resume_from=${RESUME_FROM:-none}"; } | tee "$STATUS_FILE"
exit "$rc"
