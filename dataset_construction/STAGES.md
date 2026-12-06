# Stages, file formats and LLM hand-off

All stages are file based. The scripts never call a model: they write **shard input files**, your LLM workers
write **shard output files**, and the scripts ingest them. State lives in `<out>/state.json` plus the shard files
(the files on disk are the source of truth; every command is idempotent and resumable).

`dispatch` prints, per shard, the full worker instruction (a `prompts/*_DISPATCH.md` file with its placeholders
filled) as JSON: `{kind, route, dispatch_fnv, shards: [{id, n, prompt, ...}]}`. Run each `prompt` with a worker that
has the required tools (read a local JPEG for image stages; run `t_io.py` / `t_io_tier.py` / `refcheck_io.py` to
validate and append result rows). The integration point is `cmd_dispatch` in `tiered_pipeline.py`,
`tiered_postcheck.py` and `real_val.py` (`ref-dispatch`), each documented "Call your LLM client here". You may
instead implement the worker yourself: read the shard input, call your model with the rendered prompt, and append
rows in the formats below to the `.out.jsonl` file (the helper scripts show the exact validation rules).

Common options (before the subcommand, or as environment variables; see `--help`): `--out`, `--imagenet-train`,
`--nimagenet-train`, `--imagenet-val`, `--nimagenet-val`, `--class-index`, `--scaffold`, `--risky-classes`,
`--val-sets`, `--prior-train-sets`, `--qid-prefix`, `--file-prefix`, `--gen-model/--gen-provider/--blind-model/--blind-provider`
(free-text labels stored in the records). Dataset roots are required without defaults.

## Order

| # | Stage | Command(s) | Worker | Prompt / dispatch file |
|---|---|---|---|---|
| 0 | sample one image per class (seeded) | `tiered_pipeline.py init` (or `init-from-sample --sample F`) | none | - |
| 1 | question generation (vision) | `build-gen` -> workers -> `ingest-gen` | image + text | `gen_tiered_prompt_template.md` (rendered per image into the manifest), `prompts/GEN_DISPATCH.md` |
| 2 | blind check (text only) | `build-blind` -> workers -> `ingest-blind` | text only | `prompts/BLIND_DISPATCH.md` |
|   | loop 1-2 for failures | `build-gen --scope retry` | | leaked / gate-failed questions are regenerated one tier lower, at most 3 counted attempts per image |
| 3 | final list | `assemble` | none | - |
| 4 | fabrication check (sample) | `build-fab` -> workers -> `ingest-fab` | image + text | `fabcheck_prompt_template.md`, `prompts/FAB_DISPATCH.md` |
| 4' | fabrication check (all items, majority) | `tiered_postcheck.py fab-build/fab-ingest/fab-settle`, stages A, B, C, C2 | image + text | same |
| 5 | tier-label re-check | `tiered_postcheck.py tier-build/tier-ingest/tier-settle`, stages 1, 2 | text only | `prompts/TIER_DISPATCH.md` |
| 6 | final assembly | `tiered_postcheck.py finalize` | none | - |
| 7 | validation set from ImageNet-ReaL | `real_val.py build-exclusion / filter / sample / verify` | none | - |
| 8 | referent check | `real_val.py ref-build` -> vision workers -> `ref-judge-build` -> judge workers -> `ref-flags` | vision answerer, then text judge | `prompts/REFCHECK_VISION_DISPATCH.md`, `prompts/REFCHECK_JUDGE_DISPATCH.md` |

Optional review: `build-review` (HTML/markdown pages for manual review), `status`, `verify`, `tables`.

Worker roles used in the original construction: generation and fabrication check = a vision-capable model that
can read a local image file; blind check, tier re-check and judge = a text model; referent answerer = a vision
model that sees only the image and the question. Placeholders in dispatch prompts: `{MANIFEST}` `{IN}` `{OUT}`
`{HELPER}` `{CLASSLIST}` `{N}`. Every output row gets a `_ts` timestamp from the helper script.

## File formats

Sample (`<out>/sample_1000.jsonl`, also the input of `init-from-sample`; the latter additionally needs `class_idx`):
`{item_id: "I-<wnid>", wnid, lemma, image_path, event_npz_path, img_sha256}`

Class list for the blind check: `<out>/classlist1000.txt`, one underscore class name per line, in class-index order.

### 1. Generation
- Input `<out>/shards/gen/<shard>.manifest.jsonl`: `{item_id: "A<5 digits>" (attempt id), wnid, image_path, allowed_types: [...], prompt}`
  (`prompt` = `gen_tiered_prompt_template.md` main block with `{lemma} {gloss} {banned_terms} {siblings} {tier_note}` filled).
- Worker submits one JSON line per item, in manifest order:
  `{"item_id", "type": "reasoning|spatial|recognition", "question", "evidence", "why_not_higher", "image_issue": "none|target_not_visible|mislabelled|too_small_or_cropped|text_or_collage"}`;
  an unreadable image is reported as `image_issue: "image_unreadable: <reason>"` with empty `type/question/evidence/why_not_higher`.
- `t_io.py rec gen` runs the program gate (`gate.py`, hypernym, target-reference, colour, form checks). A rejected submission prints
  `ERROR ... rejected by the program check` and is logged to `<shard>.out.jsonl.rejects.jsonl`
  (`{item_id, question, type, problems: [[kind, detail]], _ts}`); the worker rewrites and resends. After 3 rejections the next
  submission is recorded anyway with non-empty `gate_problems` (counted as a failed attempt).
- Output `<shard>.out.jsonl`: `{item_id, type, question, evidence, image_issue, why_not_higher, gate_problems: [], _ts}`.
- `ingest-gen` assigns an opaque `qid` (`<qid-prefix><5 digits>`) to each passing attempt.

### 2. Blind check
- Input `<out>/shards/blind/<shard>.in.jsonl`: `{qid, question}` (no answer, no image).
- Worker prompt gets `{CLASSLIST}`; output rows via `t_io.py blind`: `{qid, top3: [3 class names, exact class-list spelling], verdict: "instant|reasoned|stuck", _ts}`.
- `ingest-blind`: top-1 alias match with the answer lemma (rule in `pipeline.md`) = leak, regardless of verdict.

### 3. Final record (`<out>/<file-prefix>_final.jsonl`, one per accepted image)
`{wnid, answer, image_path, event_npz_path, question, type, evidence, why_not_higher, image_issue, qid, gate: "pass", blind_guard: "pass",
gen_model, date, split: "train|val", attempt, n_attempts, n_counted, blind: {top3, verdict, top3_hit},
provenance: {gen: {route, prompt_version, round, shard, start_tier}, blind: {route, prompt_version, shard, rule}, sample: {seed, img_sha256}}}`.
Also written: `<file-prefix>_failed.jsonl` (items that failed all attempts, with their attempts), `attempts_all.jsonl`, `STATS.json`.
`tiered_postcheck.py finalize` adds `type_gen` (generator label), `type` (final label), `type_review`, `fabcheck: {A, B, C, evidence_flag, note}`, `batch`.

### 4. Fabrication check
- Input manifest (`<out>/shards/fab/<shard>.manifest.jsonl` for `build-fab`; `shards/fab<S>/` for postcheck stages):
  `{item_id: "F-<qid>", image_path, prompt}` (`build-fab` also stores `item`, `type`).
- Worker rows via `t_io.py rec fab`: `{item_id, question_supported: "yes|partly|no", evidence_supported: "yes|partly|no",
  refers_to_answer: "yes|no|unclear", verdict: "pass|fail", tier_ok: "yes|no", reason}`.
- Settle rule (`fab-settle`): a vote fails at question level if `verdict == fail` and (`question_supported != yes` or `refers_to_answer != yes`);
  an item is removed when at least 2 votes (A/B/C/C2) fail at question level; evidence-only failures are kept and flagged.
  Removed items are written to `<out>/removed_fabcheck.jsonl`.

### 5. Tier re-check
- Input `<out>/shards/tier<1|2>/<shard>.in.jsonl`: `{qid, question}`; output rows via `t_io_tier.py rec`: `{qid, tier: "reasoning|spatial|recognition", _ts}`.
- Final label: generator label if it equals the stage-1 label, else the majority of (generator, stage 1, stage 2); a three-way split keeps the generator label.

### 7. ReaL-based validation set (`real_val.py`)
- `--real-json`: ImageNet-ReaL labels, a JSON list of 50000 lists of class indices; `ILSVRC2012_val_{n}` maps to `real[n-1]`; class indices refer to the sorted wnid directories of the val root.
- `build-exclusion --out F`: rows `{wnid, image, cat: "label_wrong|no_valid_label", real_wnids}` for val images whose ReaL set does not contain their label.
- `filter val.jsonl --out-kept --out-removed`: question rows (`qid, wnid, image_path, img_sha256, ...`) split by ReaL consistency.
- `sample --name N --current <questions.jsonl> [--exclude <image_path rows>] [--per-class K] [--target 4]`: top-up images for classes with fewer than `target` questions; candidates must have an event npz and a ReaL set containing the class; sampling order: exact-single-label images first, then multi-label images; output sample rows as in "Sample" plus `<out>.real.json` (tier counts, shortages).

### 8. Referent check
- `ref-build --val val.jsonl --out-dir D [--types reasoning] [--batch-prefix P] [--set NAME]`: copies/hard-links each selected image to `D/img/R####.jpg` (opaque names), writes `D/map.json` (`rid -> {qid, wnid, lemma, gloss, image_path, question, type, batch, evidence}`), `D/BUILD.json`, and `D/shards/refv/<shard>.in.jsonl` rows `{rid, image_path, question}`.
- Vision answerer rows via `refcheck_io.py rec-v`: `{rid, answer: short noun phrase (<= 60 chars), referent_clear: "yes|no", note}`.
- `ref-judge-build` -> `D/shards/refj/<shard>.in.jsonl` rows `{rid, label, label_gloss, answer}`; judge rows via `refcheck_io.py rec-j`: `{rid, verdict: "same|different|unclear", reason}`.
- `ref-flags` flags a question when the judge says `different`, or the answerer says `referent_clear == no`; judge `unclear` is listed too. It writes `D/flagged.jsonl`, `D/all_rows.jsonl`, `D/flagged.html`, `D/sheets/`, `D/FLAGGED_SUMMARY.json`. No question is deleted automatically; removal is a manual decision.
