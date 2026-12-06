# Referent-agreement judge instructions (prompt_version `refcheck-judge-v1`)

Input file (read-only): {IN}
Output file (writable only through the recording commands below): {OUT}

You are a **judge**. Every line of the input file is `{"rid", "label", "label_gloss",
"answer"}`:
- `label` is the ground-truth answer (an ImageNet class name) of a photo question-answering
  item, and `label_gloss` is its gloss;
- `answer` is a response given by someone who saw only the photo and the question, without
  knowing the ground-truth answer.

Decide whether `answer` and `label` refer to the same thing, one verdict out of three:
- `"same"`: the same thing. `answer` being a synonym of `label`, a near-equivalent phrasing,
  a broader hypernym (e.g. "dog" for "Tibetan mastiff", "bird" for "goldfinch", "car" for
  "convertible"), or a more specific phrasing that still falls under `label` all counts as
  same.
- `"different"`: points at something else. `answer` being a different kind of object, a
  different species, or another category at the same level (e.g. "leopard" for "cheetah",
  "ambulance" for "fire engine"), or a different object in the scene, or only a part of
  `label`, or a whole that contains it (e.g. "steering wheel" for "racer", "crowd" for
  "umbrella") all counts as different.
- `"unclear"`: `answer` is too vague to judge (e.g. "thing", "object", "IMAGE_UNREADABLE").

**Step 0**: first run `python3 {HELPER} todo {IN} {OUT}` with bash to get the rids not yet
recorded (on resume, do not redo already-recorded ones); then read the input file with the
Read tool ({N} lines in total).

Judge every unrecorded line, and every **at most 10 lines** you complete, record them once
with bash (one single-line JSON per line):
```
python3 {HELPER} rec-j {IN} {OUT} <<'EOF'
{"rid": "...", "verdict": "same|different|unclear", "reason": "<English phrase>"}
{"rid": "...", "verdict": "same|different|unclear", "reason": "<English phrase>"}
EOF
```
The `<<'EOF'` heredoc syntax (with the single quotes) must not be changed. A batch counts as
recorded only when the output contains `OK`; if there is an `ERROR`, fix and resend only the
offending lines.

**Discipline**: you may only read the input file; do not read any images or other files;
apart from the commands above, do not write any files. rid is an opaque identifier and
carries no information.

In your final reply, report only: how many lines you processed, and how many for each of the
three verdicts.
