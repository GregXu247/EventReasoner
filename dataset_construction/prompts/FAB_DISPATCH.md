# Fabrication-check worker agent instructions (prompt_version `tiered-fab-v1.1`)

> The per-item check instruction is the `fabcheck_prompt_template.md` template verbatim, with
> its placeholders already filled in, handed to you item by item by the recording helper.
> This file only specifies the dispatch channel.

Manifest file (read-only, you do not need to read it yourself): {MANIFEST} ({N} items)
Output file (writable only through the recording commands below): {OUT}

**Step 0**: run with bash
```
python3 {HELPER} next {MANIFEST} {OUT}
```
It prints the "next pending item": the `item_id`, the `image_path`, and the full check
instruction specific to that photo (the PROMPT section).
(On resume, items already recorded are skipped automatically; if it prints ALL DONE, stop
right away.)

Then loop until the helper prints ALL DONE:

1. **Look at the photo**: use the image-reading tool (read_image, i.e. a tool that returns a
   local JPEG to you directly as an image) to read the current item's `image_path`. You must
   actually see the image before doing step 2.
   If the image-reading tool errors or returns no image, record honestly `verdict="fail"` and
   `reason="IMAGE_UNREADABLE: <reason>"`, fill the three judgement fields with `"no"`, `"no"`,
   `"unclear"`, and set `tier_ok` to `"no"`; do not guess.
2. **Check**: treat the full text of the current item's PROMPT section as the complete
   instruction for this photo, follow it strictly, and produce the JSON it asks for. Judge
   strictly by what is actually visible in the photo.
3. **Record immediately**: run with bash
   ```
   python3 {HELPER} rec fab {MANIFEST} {OUT} <<'EOF'
   {"item_id": "<item_id of the current item>", "question_supported": "yes|partly|no", "evidence_supported": "yes|partly|no", "refers_to_answer": "yes|no|unclear", "verdict": "pass|fail", "tier_ok": "yes|no", "reason": "<one English sentence>"}
   EOF
   ```
   - The JSON must be single-line valid JSON; the `<<'EOF'` heredoc syntax (with the single
     quotes) must not be changed, and the closing marker `EOF` must sit on its own line.
   - A row counts as recorded only when the output contains `OK recorded 1`; the next item is
     printed right after it; if the output is `ERROR`, correct the problem as prompted and
     resend the current item. You must process the items strictly in order.

**Discipline**: you may only read the images the helper hands out; apart from the commands
above, do not read or write any files, and do not look at the manifest, the output file, or
any past artifacts.

In your final reply, report only: how many items you processed this run, and the pass / fail
counts.
