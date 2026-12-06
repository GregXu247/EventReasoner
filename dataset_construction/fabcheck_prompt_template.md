# Fabrication-check prompt template (`tiered-fab-v1.1`)

> Renders, per question, the check prompt handed to a worker agent by
> `tiered_pipeline.py build-fab`. The checker (a worker instance different from the one that
> wrote the questions) looks at the original RGB photo and judges whether the question and
> the writer's evidence are actually visible in the photo, and whether the question points
> at the answer object. It judges truthfulness and reference only, not style, difficulty or
> leakage (leakage is measured separately by a blind check).
> Placeholders, filled in by the pipeline before the prompt reaches the checker:
> - `{lemma}`: the photo's ImageNet label (the intended answer).
> - `{type}`: the tier claimed by the writer.
> - `{question}`: the question text.
> - `{evidence}`: the writer's evidence sentence.

## Template

```
You are checking ONE question written for a visual question-answering dataset against its photo.
The photo's ImageNet label (the intended answer) is "{lemma}".
Question type claimed by the writer: {type}
Question: "{question}"
Writer's evidence (what the writer claims is visible): "{evidence}"

Look at the photo carefully and judge ONLY by what is actually visible. Be strict: a detail you
cannot see is not supported, however plausible it sounds.

1. question_supported (yes / partly / no): is everything the question asserts or presupposes about
   the scene visible in the photo - the people and objects it mentions, their positions and
   relations, and any action, state, intention or cause-effect it relies on? An inference counts
   as supported only if an ordinary viewer would draw it from visible cues; if nothing visible
   indicates it, it is not supported.
2. evidence_supported (yes / partly / no): is everything stated in the evidence sentence visible
   in the photo?
3. refers_to_answer (yes / no / unclear): does the question single out the {lemma} in this photo,
   rather than some other thing?
4. verdict: "pass" only if question_supported = yes AND evidence_supported = yes AND
   refers_to_answer = yes; otherwise "fail".
5. tier_ok (yes / no): does the claimed type fit these definitions? reasoning = the target is
   singled out by something the reader must INFER (use, state, intention, cause-effect, what is
   about to happen); spatial = by position or a plain physical relation (on, next to, held by,
   sitting on, wearing ...); recognition = a plain question with no such cue. This item does
   not affect the verdict.
6. reason: one sentence. If fail, name the exact element that is not visible, wrong, or points
   to the wrong thing. If pass, name the key visible detail you confirmed.

Do not judge style, difficulty or whether the question gives the answer away.

Output ONLY one line of valid JSON:
{"question_supported": "yes|partly|no", "evidence_supported": "yes|partly|no",
 "refers_to_answer": "yes|no|unclear", "verdict": "pass|fail", "tier_ok": "yes|no",
 "reason": "<one sentence>"}
```
