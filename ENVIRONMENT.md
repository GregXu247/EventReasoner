# Environment

Hardware used for all reported runs: 4 x NVIDIA GeForce RTX 4090 (24 GB), Ubuntu, Python 3.10.12.
Rendering, jsonl conversion and scoring need only CPU (`numpy`, `pillow`).

## Main environment (SFT, GRPO, LoRA merge, inference, zero-shot baselines)

Built by `scripts/setup_env.sh` (single `pip install` resolve). Key versions (full list: `requirements-lock.txt`):

| package | version |
|---|---|
| torch / torchvision | 2.10.0 / 0.25.0 |
| vllm | 0.19.1 |
| transformers | 5.8.1 |
| ms-swift (pip) | 4.2.2 |
| peft / trl / accelerate | 0.19.1 / 0.29.1 / 1.14.0 |
| qwen-vl-utils / av | 0.0.14 / 17.1.0 |
| triton / flashinfer-python | 3.6.0 / 0.6.6 |
| numpy / pillow | 2.2.6 / 11.3.0 |

vLLM colocate mode needs `--vllm_mm_processor_cache_gb 0` (ms-swift issue #9136); the GRPO script sets it.

## ms-swift source used for GRPO

GRPO training is launched from an ms-swift source checkout rather than the pip package:

- repository: https://github.com/modelscope/ms-swift
- commit: `bd43a29ad71fd246ee27b934b138a43cfda641b8` (`swift.__version__` = `4.4.0.dev0`)
- local modifications: none.

`training/run_nimagenet_grpo.sh` takes `SWIFT_REPO=<checkout>` and puts it first on `PYTHONPATH`; the training
log of the reported run shows `swift.__version__: 4.4.0.dev0`. SFT, LoRA merging and inference ran with the
pip package (`swift.__version__: 4.2.2`).

## Models

| use | model | source |
|---|---|---|
| base model, SFT start | Qwen3-VL-4B-Instruct | Hugging Face / ModelScope `Qwen/Qwen3-VL-4B-Instruct` (directory name `Qwen3-VL-4B-Instruct`; ModelScope `master` at download time, revision not pinned) |
| GRPO start | base + merged 3-epoch SFT LoRA | `scripts/merge_lora.sh` |

Zero-shot baselines (Hugging Face revisions used):

| directory | repository | revision |
|---|---|---|
| Qwen2.5-VL-3B-Instruct | Qwen/Qwen2.5-VL-3B-Instruct | 66285546d2b821cf421d4f5eb2576359d3770cd3 |
| Qwen2.5-VL-7B-Instruct | Qwen/Qwen2.5-VL-7B-Instruct | cc594898137f460bfe9f0759e9844b3ce807cfb5 |
| Qwen3-VL-8B-Instruct | Qwen/Qwen3-VL-8B-Instruct | 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b |
| InternVL3_5-4B | OpenGVLab/InternVL3_5-4B | 481f6e32467eab4e922ccd7fd6cf420441a62331 |
| InternVL3_5-8B | OpenGVLab/InternVL3_5-8B | 9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79 |
| Qwen3.5-4B | Qwen/Qwen3.5-4B | 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a |
| Qwen3.5-9B | Qwen/Qwen3.5-9B | c202236235762e1c871ad0ccb60c8ee5ba337b9a |
| MiniCPM-V-4_5 | openbmb/MiniCPM-V-4_5 | daef484c35ec93210ec93c5e901f8f3e9b78ee34 |

## Extra environments for two baselines

- InternVL3.5 and MiniCPM-V-4.5 additionally need `decord==0.6.0` and `timm==1.0.30`. They were installed with
  `pip install --no-deps --target <overlay_dir> decord==0.6.0 timm==1.0.30` and put on `PYTHONPATH` only for these
  models (`OVERLAY=<overlay_dir>` in `evaluation/run_zeroshot_baselines.sh`); the Qwen models run without it.
- MiniCPM-V-4.5 runs in a second environment with transformers 4.x and ms-swift 3.x
  (vllm 0.19.0, transformers 4.57.6, ms-swift 3.12.6, torch 2.10.0, decord 0.6.0, timm 1.0.30; full list
  `requirements-minicpm-lock.txt`), passed as `PY_TF4`.
