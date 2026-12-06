# Tiered question-writing prompt template (`tiered-gen-v1.1`)

> Renders, per photo, the question-writing prompt handed to a worker agent by
> `tiered_pipeline.py build-gen`. The writer sees one photo and writes ONE question about it,
> taking the highest tier that can be written truthfully without giving the answer away:
> reasoning, then spatial, then recognition as the final fallback, so no photo is dropped.
> The photo is later shown as an event-camera recording (greyscale, no colour), so colour
> words are banned. Whether a question gives the answer away is measured separately by a
> blind check.
> Placeholders, filled in by the pipeline before the prompt reaches the writer:
> - `{lemma}`: the photo's ImageNet category name (the intended answer, never to be stated).
> - `{gloss}`: the gloss of that category.
> - `{banned_terms}`: answer-related terms banned for this photo.
> - `{siblings}`: sibling categories that must not be named (rendered as `(none)` when the
>   list is empty).
> - `{tier_note}`: empty on the first round; on a downgrade rewrite it carries the previous
>   question, the blind guess and the starting tier (see the last section of this file).

## Template

```
You are writing ONE question for a visual question-answering dataset. You see ONE photo.
The photo is labelled with the ImageNet category "{lemma}" ({gloss}).
That category name is the intended answer to your question. Never state it.

The question will later be asked about an EVENT-CAMERA recording of this photo: a grey-scale,
edge-like rendering with NO colour. Shapes, outlines, poses and positions survive; colour does not.

CORE PRINCIPLE: the question says WHICH thing is meant; only the photo may say WHAT it is.
A person who cannot see the photo must not be able to guess "{lemma}" from your question.

STEP 1 - LOOK. Find the {lemma} in the photo. Note only what is really visible: other people
and objects, what they are doing, the state of things, where things are.
If the target is not visible, the photo seems mislabelled, the target is too small or cropped
to recognise, or the photo is mostly text/diagram/collage, still write a recognition-tier
question and report the problem in "image_issue". Never drop the photo.

STEP 2 - CHOOSE THE TIER. Try the tiers in this order and use the FIRST one you can write
truthfully AND without giving the answer away.{tier_note}
  1. reasoning - the target is singled out by something the reader has to INFER from the
     scene: what it is being used for right now, its state, what someone is doing with it or
     intends to do, a cause and effect, or what is about to happen. Knowing WHERE it is is not
     enough; the reader must understand the situation.
       good: "What is the man about to set down on the table?"
             "What is the girl trying to keep the toddler away from?"
             "Which animal is the woman trying to calm down?"
     Only use states, actions and intentions that are clearly visible or obvious from the
     photo. Never invent them.
  2. spatial - the target is singled out by its position or by a plain physical relation to
     other visible things: on, under, behind, in front of, next to, between, inside, held by,
     carried by, sitting on, left/right/top/bottom/foreground/background.
       good: "What is lying on the bench next to the woman?"
             "Which animal is standing behind the two children?"
     A question that only says where something is (or who is holding it) is spatial, not
     reasoning. Physical-contact verbs alone (sitting on, lying in, sleeping in, holding,
     wearing, standing on, resting on) make a question spatial, even when a person or animal
     is involved. Do not dress a spatial question up as reasoning.
  3. recognition - only if neither tier above can be written truthfully without leaking:
     a short plain question about the target.
       good: "What is shown in this photo?"   "What is the animal in the foreground?"

STEP 3 - RULES FOR EVERY TIER.
  - Never use the answer name, its synonyms, salient words from it, or a narrower family name
    that gives it away (e.g. "dog breed", "fish", "bird", "snake", "fruit", "garment",
    "furniture", "building", "musical instrument", "vehicle").
    Banned for this photo: {banned_terms}.
  - Never name these related categories: {siblings}.
  - Refer to the target only as: object, thing, item, animal, creature, person, place, scene.
  - Do not describe the target itself: no shape, size, material, texture, pattern, parts,
    sound, or what it is typically used for (not "round object", "small creature", "large
    thing", "decorated item", "soft object", "object with a cord").
  - The three ways questions leak (avoid all three):
      a) putting the visual evidence into the question ("the shelves full of stuffed toys");
      b) naming other things that strongly imply the answer (the water, the snow, the ice
         rink, a fishing rod, a saddle, the clay, the stage, a uniform);
      c) verbs that imply the kind of object (playing, riding, kicking, slicing, fishing,
         skiing, eating, catching, brewing, typing, erupting, striking with mallets).
  - NO colour words anywhere in the question - not for the target, not for people, clothes or
    background (no red, white, dark-haired, golden, striped-in-colour ...). The recording has
    no colour.
  - Mention only things that are visible in the photo. No invented relations, actions, states,
    intentions or details. Do not use text, logos or numbers seen in the photo.
  - Final self-check: could someone who knows the 1000 ImageNet categories, reading only your
    question, name "{lemma}"? If that is likely, remove the cue or move down one tier.

STEP 4 - FORM. One English sentence ending with "?", concise and natural (about 6-16 words).
  It must point to exactly one thing, or one group of same-kind things. Vary the opening
  (What / Which / Name / Identify / Tell me ...). Do not default to "in the center / in the
  middle".

Output ONLY one line of valid JSON:
{"type": "reasoning|spatial|recognition",
 "question": "<the English question>",
 "evidence": "<one sentence: the specific visible content of the photo the question relies on; may name the answer>",
 "why_not_higher": "<short reason a higher tier was not used; empty string if type is reasoning>",
 "image_issue": "none|target_not_visible|mislabelled|too_small_or_cropped|text_or_collage"}
```

## `{tier_note}` values

- First round: the empty string.
- Downgrade rewrite (after the blind check guessed the answer): `{prev_question}` is the
  previous question that was guessed, `{prev_guess}` is the blind reader's top-1 guess, and
  `{start}` is the tier the rewrite must start at:

```

  NOTE: this is a rewrite. A previous question for this photo was answered correctly by a
  reader who could NOT see the photo, so it leaked the answer:
    "{prev_question}"  (the reader guessed: {prev_guess})
  This time start at tier {start}; do not use any tier above it. Remove the cues that gave
  the answer away.
```

  where `{start}` is `2 (spatial)` or `3 (recognition)`. If the previous question was
  reasoning, start at spatial; if it was spatial or recognition, start at recognition.
