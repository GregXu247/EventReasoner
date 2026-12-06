#!/usr/bin/env bash
# Build the Python environment used for SFT / GRPO / evaluation (vLLM 0.19.1 + ms-swift 4.2.2) and fetch the
# ms-swift source checkout that GRPO training is run from.
#
# Usage: bash scripts/setup_env.sh <venv_dir> <ms_swift_checkout_dir>
# Needs python3.10 and network access. Refuses to overwrite existing directories.
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: $0 <venv_dir> <ms_swift_checkout_dir>" >&2; exit 2; }
VENV="$1"; SWIFT_DIR="$2"
SWIFT_COMMIT=bd43a29ad71fd246ee27b934b138a43cfda641b8
for d in "$VENV" "$SWIFT_DIR"; do
    [[ ! -e $d ]] || { echo "refusing to overwrite existing $d" >&2; exit 1; }
done

python3.10 -m venv "$VENV"
source "$VENV/bin/activate"
pip install -U pip 2>&1 | tail -1

# Single resolve so pip picks a consistent set:
#   vllm 0.19.1 -> torch 2.10.0 (cu12.8), triton 3.6, flashinfer 0.6.6; transformers 5.8.x.
# The complete set of installed versions is in requirements-lock.txt.
pip install "ms-swift==4.2.2" "vllm==0.19.1" "av" "qwen-vl-utils==0.0.14" 2>&1 | tail -3

echo "=== pip check ==="
pip check

echo "=== import smoke ==="
python - <<'PY'
import torch, vllm, swift, transformers
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
print("vllm", vllm.__version__)
print("swift", swift.__version__)
print("transformers", transformers.__version__)
PY

# ms-swift source used for GRPO training (the training script runs from this checkout).
git clone https://github.com/modelscope/ms-swift.git "$SWIFT_DIR"
git -C "$SWIFT_DIR" checkout "$SWIFT_COMMIT"

echo "env ready: $VENV ; ms-swift source: $SWIFT_DIR @ $SWIFT_COMMIT"
echo "note: vLLM colocate mode needs --vllm_mm_processor_cache_gb 0 (ms-swift issue #9136); training/run_nimagenet_grpo.sh sets it."
