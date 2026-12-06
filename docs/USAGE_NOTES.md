# Usage notes (script inputs, outputs and call order)

Paths below are placeholders. `data/eventreasoner24k_{train,val}.jsonl` fields: `qid, split, tier
(reasoning|spatial|recognition), question, answer (ImageNet class name), wnid, imagenet_image (relative to the
ImageNet root), nimagenet_event (relative to the N-ImageNet root)`.

## Order of use

1. (optional) `dataset_construction/` - rebuild questions with your own LLM client (see `dataset_construction/STAGES.md`).
2. `rendering/render_nimagenet_image.py` - events -> PNG.
3. `rendering/make_nimagenet_image_jsonl.py` - release manifest -> ms-swift jsonl (SFT, GRPO, eval).
4. `training/run_nimagenet_sft.sh` - SFT LoRA.
5. `scripts/merge_lora.sh` - merge SFT LoRA into the base model (GRPO start point).
6. `training/run_nimagenet_grpo.sh` - GRPO (reward plugin `training/nimagenet_reward_plugin.py`).
7. `evaluation/eval_nimagenet_grpo_ckpt.sh` - merge, infer, score a checkpoint.
8. `evaluation/run_zeroshot_baselines.sh` - nine zero-shot baselines.
Environment: `scripts/setup_env.sh`, `requirements.txt`, `ENVIRONMENT.md`.

## Scripts

### rendering/render_nimagenet_image.py
- In: `--manifest` (repeatable, release jsonl), `--nimagenet-root`, `--out-root`, `--jobs` (32).
- Out: `<out-root>/<split>/<wnid>/<stem>.png` (640x480 RGB, lossless) and `<stem>.json`
  (`source_npz, width, height, num_events, duration_us`). Existing png+json pairs are skipped; exits non-zero on any error.
- Rendering: all events of a recording accumulated per pixel by polarity, log1p, scaled by the 99.5th percentile of
  non-zero values, R = positive, B = negative, G = 0.25 x max(pos, neg). The npz holds an `event_data` structured array (`x, y, t, p`).

### rendering/make_nimagenet_image_jsonl.py
- In: `--manifest`, `--image-root` (render output), `--imagenet-root`, `--nimagenet-root`, `--mode sft|eval`, `--out`.
- Out: one jsonl row per question: `messages` (user `"<image>\n{question}\nAnswer with the object category name."`;
  `--mode sft` adds assistant `"<answer>{answer}</answer>"`), `images` (rendered PNG), `solution`, `data_type`
  (`nimagenet_l1`), `wnid`, `qa_id` (= qid), `type` (= tier), `image_path` (= imagenet-root/imagenet_image),
  `event_npz_path` (= nimagenet-root/nimagenet_event). Refuses to overwrite; fails on missing image or duplicate qid.
- Use `--mode sft` on the train manifest for SFT, `--mode eval` on the train manifest for GRPO (prompt only) and on the val manifest for evaluation.

### training/run_nimagenet_sft.sh
- Env: `RUN_KIND` (sanity|formal), `MODEL` (Qwen3-VL-4B-Instruct dir), `DATASET` (SFT jsonl), `EXPECTED_ROWS` (20000),
  `OUTPUT_DIR`, `LOG_FILE`, `STATUS_FILE` (all fresh); optional `EPOCHS` (3), `GPUS` (0,1,2,3), `SYSTEM_PROMPT`.
- Out: ms-swift run dir `OUTPUT_DIR/v*-*/checkpoint-*` (LoRA adapters), log, status file (exit code, dataset sha256, last checkpoint).
- Reported setting: 3 epochs, 1875 steps, the last checkpoint is the SFT adapter.

### scripts/merge_lora.sh `<base_model> <adapter_ckpt> <output_dir>`
- `swift export --merge_lora true` on CPU, model type `qwen3_vl` (override with `MODEL_TYPE`). Out: a full merged model directory.

### training/run_nimagenet_grpo.sh
- Env: `RUN_KIND`, `MODEL` (merged SFT model; use the base model for RL without SFT), `DATASET` (GRPO jsonl, 20000 rows),
  `SWIFT_REPO` (ms-swift checkout, commit in ENVIRONMENT.md); optional `MAX_STEPS` (30000), `RESUME_FROM` (checkpoint dir), `RUN_TAG`,
  `OUTPUT_ROOT` (outputs/grpo), `LOG_ROOT` (logs), `GPUS`, `VLLM_GPU_MEM_UTIL` (0.53), `NIMAGENET_REWARD=strict`, `CHECK_GPU_IDLE=1`.
- Out: `<OUTPUT_ROOT>/<RUN_KIND>[_<RUN_TAG>]/v*-*/checkpoint-<step>` (every 100 steps, full state), log, status file.
- Reward: `nimagenet_classname` only (1 if the `<answer>` text matches the class name by the alias rule, else 0), weight 1.
- Long runs were done in segments: start with `MAX_STEPS=30000`, stop, continue with `RESUME_FROM=<checkpoint> RUN_TAG=<new tag>` (new output dir).

### training/nimagenet_reward_plugin.py, training/rank_device_pin/sitecustomize.py
- Plugin: loaded through `--external_plugins`; imports `evaluation/score_nimagenet.py` and `evaluation/imagenet_class_index.json`.
- `rank_device_pin`: puts each torchrun rank on its own GPU at interpreter start (`PIN_RANK_DEVICE=1`), saving ~1.2 GB on GPU 0 that vLLM colocate needs; no effect on computation.

### evaluation/infer_baselines.py
- In: ms-swift eval jsonl, model dir, system-prompt file; `--shard i --num-shards N`; greedy, 1024 new tokens, max len 8192.
  `--model-type` sets the ms-swift model type when the model directory has no `args.json` (e.g. models merged from the released LoRA weights).
- Out: input rows + `completions`, `finish_reason`, `prompt_tokens` (+ `error`).

### evaluation/score_nimagenet.py
- In: `--glob` of inference outputs. Out: `--out` summary (`rows, classes, accuracy, empty_or_unparsed, truncated, errors, by_type`) and optional `--rows` per-question file.
- Rule: answer = first `<answer>...</answer>` (else full text); normalise (drop parentheses and text after the first comma, lowercase, alphanumerics only);
  correct if equal to, or word-boundary-containing, the answer lemma or the ImageNet class name of the wnid.

### evaluation/eval_nimagenet_grpo_ckpt.sh
- Env: `BASE`, `DATA` (val eval jsonl), `OUT` (fresh); optional `SFT_LORA`, `GRPO_LORA`, `GPUS`, `SYSTEM_PROMPT`, `MERGED_ROOT`.
- Out: `OUT/val_shard*.jsonl`, `score.json`, `scored.jsonl`, `meta.txt`, `logs/`. Full pipeline model = BASE + SFT_LORA merged, then + GRPO_LORA merged.

### evaluation/run_zeroshot_baselines.sh
- Env: `VAL`, `MODELS_DIR`, `OUT`; optional `PY_MAIN`, `PY_TF4`, `OVERLAY`, `SMOKE=1`. Out: per-model `val_<name>_shard*.jsonl`, `score_<name>.json`, `scored_<name>.jsonl`.

### scripts/setup_env.sh `<venv_dir> <ms_swift_checkout_dir>`
- Creates the venv, installs pinned packages, clones ms-swift and checks out the training commit.

### dataset_construction/
- See `dataset_construction/STAGES.md` (stage order, JSON formats, LLM hand-off points) and `pipeline.md` (program gate, blind check, alias rule).
  The scripts never call a model; they write shard input files and read shard output files.
