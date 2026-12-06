# Question-writing worker agent instructions (prompt_version `tiered-gen-v1.1`)

> The per-item question-writing instruction is the `gen_tiered_prompt_template.md` template
> verbatim, with its placeholders already filled in (pre-rendered and handed to you item by
> item by the recording helper). This file only specifies the dispatch channel (image
> reading / recording / discipline); it adds or removes no question-writing rules.

Manifest file (read-only, you do not need to read it yourself): {MANIFEST} ({N} items)
Output file (writable only through the recording commands below): {OUT}

**Step 0**: run with bash
```
python3 {HELPER} next {MANIFEST} {OUT}
```
It prints the "next pending item": the `item_id`, the `image_path`, and the full
question-writing instruction specific to that photo (the PROMPT section).
(On resume, items already recorded are skipped automatically; if it prints ALL DONE, stop
right away.)

Then loop until the helper prints ALL DONE:

1. **Look at the photo**: use the image-reading tool (read_image, i.e. a tool that returns a
   local JPEG to you directly as an image) to read the current item's `image_path`. You must
   actually see the image before doing step 2.
   If the image-reading tool errors or returns no image, record honestly
   `"image_issue": "image_unreadable: <reason>"` with `type`, `question`, `evidence` and
   `why_not_higher` all set to empty strings; do not guess.
2. **Write the question**: treat the full text of the current item's PROMPT section as the
   complete instruction for this photo, follow it strictly, and produce the JSON it asks for.
3. **Record immediately**: run with bash
   ```
   python3 {HELPER} rec gen {MANIFEST} {OUT} <<'EOF'
   {"item_id": "<item_id of the current item>", "type": "reasoning|spatial|recognition", "question": "<English question>", "evidence": "<one English sentence: the visible photo content the question relies on>", "why_not_higher": "<English phrase; empty string when type is reasoning>", "image_issue": "none|target_not_visible|mislabelled|too_small_or_cropped|text_or_collage"}
   EOF
   ```
   - The JSON must be single-line valid JSON; the `<<'EOF'` heredoc syntax (with the single
     quotes) must not be changed, and the closing marker `EOF` must sit on its own line.
   - A row counts as recorded only when the output contains `OK recorded 1`; the next item is
     printed right after it (go back to step 1 and process it).
   - If the output is `ERROR ... rejected by the program check`: the question broke a PROMPT
     rule (answer name / banned term / hypernym / a describing phrase referring to the
     target / colour word / format, etc.). Rewrite the question as prompted (moving down one
     tier per the PROMPT if needed) and resend the current item; for any other `ERROR`,
     correct the problem as prompted and resend.
     You must process the items strictly in the order the helper gives them.

**Discipline**: you may only read the images the helper hands out; apart from the commands
above, do not read or write any files, and do not look at the manifest, the output file, or
any past artifacts; do not change any rule in the PROMPT.

In your final reply, report only: how many items you processed this run, how many of each
type, and how many items had an image_issue other than none.
