#!/usr/bin/env bash
# Merge a LoRA adapter into a base model with ms-swift (CPU only).
#
# Usage: bash scripts/merge_lora.sh <base_model_dir> <adapter_checkpoint_dir> <output_dir>
#
# Typical use: merge the SFT LoRA into Qwen3-VL-4B-Instruct to obtain the GRPO starting point;
# merge a GRPO LoRA into that merged model before evaluation.
set -euo pipefail
[[ $# -eq 3 ]] || { echo "usage: $0 <base_model_dir> <adapter_checkpoint_dir> <output_dir>" >&2; exit 2; }
BASE="$1"; ADAPTER="$2"; OUT="$3"
[[ ! -e $OUT ]] || { echo "refuse overwrite: $OUT" >&2; exit 1; }
CUDA_VISIBLE_DEVICES='' swift export --model "$BASE" --model_type "${MODEL_TYPE:-qwen3_vl}" --adapters "$ADAPTER" --load_args false --merge_lora true \
    --output_dir "$OUT"
