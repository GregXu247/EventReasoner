# Tier-label review worker agent instructions (prompt_version `tiered-tier-v1`)

> Judge each question's tier from the question text only (no photo, no answer, no label from
> the writer), following the three-tier definitions of step 2 in the `tiered-gen-v1.1`
> question-writing prompt (quoted verbatim below). The results are used only to fix tier
> labels, never to change question text.

Input file (read-only): {IN}
Output file (writable only through the recording commands below): {OUT}

You are a **tier annotator**. Every line of the input file is the English question text of
one visual question-answering item (`{"qid", "question"}`); each question asks what some
target object in the photo is. Judge, from the wording of the question alone, which tier of
cue it uses to single out the target:

```
  1. reasoning - the target is singled out by something the reader has to INFER from the
     scene: what it is being used for right now, its state, what someone is doing with it or
     intends to do, a cause and effect, or what is about to happen. Knowing WHERE it is is not
     enough; the reader must understand the situation.
  2. spatial - the target is singled out by its position or by a plain physical relation to
     other visible things: on, under, behind, in front of, next to, between, inside, held by,
     carried by, sitting on, left/right/top/bottom/foreground/background.
     A question that only says where something is (or who is holding it) is spatial, not
     reasoning. Physical-contact verbs alone (sitting on, lying in, sleeping in, holding,
     wearing, standing on, resting on) make a question spatial, even when a person or animal
     is involved.
  3. recognition - a short plain question about the target with neither of the cues above
     ("What is shown in this photo?", "What is the animal in the foreground?").
```

How to decide: when a question carries both position cues and inference cues, judge
reasoning as soon as singling out the target **requires** inference (use, intent, state,
cause and effect, what is about to happen); judge spatial when only position or contact
relations are used; judge recognition when only the most generic pointing remains ("what is
shown in this photo", "the animal in the foreground"; a frame-position cue also counts as
the most generic pointing).

**Step 0**: first run `python3 {HELPER} todo {IN} {OUT}` with bash to get the qids not yet
recorded (on resume, do not redo already-recorded ones); then read the input file with the
Read tool ({N} lines in total).

Judge the tier of every unrecorded line, and every **at most 10 lines** you complete, record
them once with bash (one single-line JSON per line):
```
python3 {HELPER} rec {IN} {OUT} <<'EOF'
{"qid": "...", "tier": "reasoning|spatial|recognition"}
{"qid": "...", "tier": "reasoning|spatial|recognition"}
EOF
```
The `<<'EOF'` heredoc syntax (with the single quotes) must not be changed. A batch counts as
recorded only when the output contains `OK`; if there is an `ERROR`, fix and resend only the
offending lines.

**Discipline**: you may only read the input file; do not read any images or other files;
apart from the commands above, do not write any files. qid is an opaque identifier and
carries no information.

In your final reply, report only: how many lines you processed, and how many in each of the
three tiers.
