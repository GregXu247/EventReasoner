# EventReasoner: Event-based Visual Reasoning with Verifiable Rewards

EventReasoner trains a multimodal large language model to reason over event-camera observations. It combines reasoning-oriented data construction with group relative policy optimization (GRPO) on verifiable rewards.

This repository contains:

- **EventReasoner-24K**: 24,000 questions on N-ImageNet recordings (20,000 train, 4,000 validation). Each question refers to a target object through contextual, functional, or spatial cues, and its category label serves as the verifiable answer.
- **Code** for question construction, event rendering, supervised fine-tuning (SFT), GRPO training, and evaluation, built on [ms-swift](https://github.com/modelscope/ms-swift) and [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).
- **LoRA weights** of the SFT and GRPO stages, on the [Releases](https://github.com/GregXu247/EventReasoner/releases) page.

## Results

Accuracy (%) on the EventReasoner-24K validation set:

| Model | Reasoning | Spatial | Recognition | Overall |
|---|---:|---:|---:|---:|
| Qwen3-VL-4B (base) | 4.32 | 4.43 | 8.28 | 5.28 |
| + SFT | 15.32 | 18.56 | 22.82 | 19.10 |
| + SFT + GRPO (EventReasoner) | **28.29** | **31.42** | **35.79** | **32.00** |

## Weights

| File | Content |
|---|---|
| [eventreasoner_sft_lora.zip](https://github.com/GregXu247/EventReasoner/releases/latest/download/eventreasoner_sft_lora.zip) | SFT LoRA (rank 8, language and vision modules) on Qwen3-VL-4B-Instruct |
| [eventreasoner_grpo_lora.zip](https://github.com/GregXu247/EventReasoner/releases/latest/download/eventreasoner_grpo_lora.zip) | GRPO LoRA (rank 8, language model) on the SFT-merged model |

The GRPO LoRA is applied on top of the merged SFT model. To evaluate the full model, unzip both files and run:

```bash
BASE=<Qwen3-VL-4B-Instruct dir> SFT_LORA=eventreasoner_sft_lora GRPO_LORA=eventreasoner_grpo_lora \
DATA=jsonl/val.jsonl OUT=eval/eventreasoner \
bash evaluation/eval_nimagenet_grpo_ckpt.sh
```

`jsonl/val.jsonl` is built in steps 1 and 2 of [Usage](#usage). To use the model directly, merge the two adapters in order with `scripts/merge_lora.sh` and load the result like Qwen3-VL-4B-Instruct. Use the system prompt in `prompts/system_prompt.txt`, a rendered event image, and the question followed by `Answer with the object category name.` as the user turn.

## Repository layout

```
data/                    EventReasoner-24K question files and data card
dataset_construction/    question generation pipeline (program gate, blind check, fabrication check, tiering)
rendering/               N-ImageNet events -> RGB event images, and ms-swift jsonl conversion
training/                SFT and GRPO launch scripts, reward plugin
evaluation/              inference, scoring, zero-shot baselines
prompts/                 system prompt used for training and evaluation
scripts/                 environment setup and LoRA merging
docs/USAGE_NOTES.md      inputs, outputs and options of every script
ENVIRONMENT.md           package versions, ms-swift commit, hardware
```

## Setup

```bash
bash scripts/setup_env.sh <venv_dir> <ms_swift_checkout_dir>
source <venv_dir>/bin/activate
```

Download [N-ImageNet](https://github.com/82magnolia/n_imagenet), [ImageNet (ILSVRC2012)](https://www.image-net.org/), and [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct). The question files reference recordings and images by paths relative to the N-ImageNet and ImageNet roots. See [data/README.md](data/README.md) for the record format.

## Usage

**1. Render event images**

```bash
python rendering/render_nimagenet_image.py \
    --manifest data/eventreasoner24k_train.jsonl --manifest data/eventreasoner24k_val.jsonl \
    --nimagenet-root <N-ImageNet root> --out-root <event image dir>
```

Each recording is rendered into one 640x480 image. All events are accumulated per pixel by polarity, log-scaled, and normalized. Positive events go to the red channel and negative events to the blue channel.

**2. Build training and evaluation files**

```bash
COMMON="--image-root <event image dir> --imagenet-root <ImageNet root> --nimagenet-root <N-ImageNet root>"
python rendering/make_nimagenet_image_jsonl.py --manifest data/eventreasoner24k_train.jsonl $COMMON --mode sft  --out jsonl/train_sft.jsonl
python rendering/make_nimagenet_image_jsonl.py --manifest data/eventreasoner24k_train.jsonl $COMMON --mode eval --out jsonl/train_grpo.jsonl
python rendering/make_nimagenet_image_jsonl.py --manifest data/eventreasoner24k_val.jsonl   $COMMON --mode eval --out jsonl/val.jsonl
```

**3. SFT**, LoRA rank 8 on the language and vision modules, 3 epochs

```bash
RUN_KIND=formal MODEL=<Qwen3-VL-4B-Instruct dir> DATASET=jsonl/train_sft.jsonl \
OUTPUT_DIR=outputs/sft LOG_FILE=logs/sft.log STATUS_FILE=logs/sft.status \
bash training/run_nimagenet_sft.sh

bash scripts/merge_lora.sh <Qwen3-VL-4B-Instruct dir> outputs/sft/<version>/checkpoint-1875 outputs/sft_merged
```

**4. GRPO**, a new LoRA of rank 8 on the language model, 30,000 steps. The reward is 1 if the category name in `<answer>...</answer>` matches the label and 0 otherwise.

```bash
RUN_KIND=formal MODEL=outputs/sft_merged DATASET=jsonl/train_grpo.jsonl SWIFT_REPO=<ms_swift_checkout_dir> \
bash training/run_nimagenet_grpo.sh
```

The script uses 4 GPUs with vLLM in colocate mode by default. Set `GPUS` to change this and `RESUME_FROM=<checkpoint>` to continue a run.

**5. Evaluate**

```bash
BASE=<Qwen3-VL-4B-Instruct dir> SFT_LORA=<SFT checkpoint> GRPO_LORA=<GRPO checkpoint> \
DATA=jsonl/val.jsonl OUT=eval/eventreasoner \
bash evaluation/eval_nimagenet_grpo_ckpt.sh
```

The script merges the adapters, runs greedy inference, and writes overall and per-tier accuracy to `eval/eventreasoner/score.json`. A prediction is correct if its normalized answer equals or contains the ImageNet category name on word boundaries. `evaluation/run_zeroshot_baselines.sh` evaluates the zero-shot baselines in the same way.

**Question construction.** `dataset_construction/` contains the pipeline that produced EventReasoner-24K. The scripts prepare the inputs for each LLM stage and validate its outputs, and the LLM calls are made by any client you choose. See `dataset_construction/pipeline.md` and `dataset_construction/STAGES.md`.

## License

The code is released under the [Apache License 2.0](LICENSE). The EventReasoner-24K question files are released under [CC BY-NC 4.0](data/LICENSE). N-ImageNet, ImageNet, and Qwen3-VL remain under their own licenses.

## Citation

```bibtex
@misc{xu2026eventreasoner,
  title  = {EventReasoner: Event-based Visual Reasoning with Verifiable Rewards},
  author = {Xu, Yijin and Li, Wenhui and Chen, Yuhao and Wei, Hualiang and Wang, Ying},
  year   = {2026},
  url    = {https://github.com/GregXu247/EventReasoner}
}
```
