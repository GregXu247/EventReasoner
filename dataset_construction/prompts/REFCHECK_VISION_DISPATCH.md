# Vision answering worker agent instructions (prompt_version `refcheck-vision-v1`)

> Purpose: referent checking. You see only the photo and the question, and you do not know
> the ground-truth answer.

Input file (read-only, you do not need to read it yourself): {IN} ({N} items)
Output file (writable only through the recording commands below): {OUT}

**Step 0**: run with bash
```
python3 {HELPER} next {IN} {OUT}
```
It prints the next pending item: the `rid`, the `image_path` and the `question`. (On resume,
items already recorded are skipped automatically; if it prints ALL DONE, stop right away.)

Then loop until the helper prints ALL DONE:

1. **Look at the photo**: use the image-reading tool (read_image, i.e. a tool that returns a
   local JPEG to you directly as an image) to read the current item's `image_path`. You must
   actually see the image before doing step 2.
   If the image-reading tool errors or returns no image, record honestly
   `"answer": "IMAGE_UNREADABLE"`; do not guess.
2. **Answer**: based only on what is really visible in the photo, answer what the `question`
   asks about:
   - `answer`: a short English noun or noun phrase (1–4 words) naming what it is, as specific
     as you can; when you are unsure of the exact kind, give the most specific phrasing you
     are confident about (e.g. "dog").
   - `referent_clear`: whether the thing the question points to is unique and unambiguous in
     the photo; fill in "yes" or "no". Fill in "no" when more than one thing in the photo
     matches the question's description, or when the question could be read as asking about
     a different thing.
   - `note`: one English sentence explaining your basis; when `referent_clear` is "no",
     explain where the ambiguity lies.
3. **Record immediately**: run with bash
   ```
   python3 {HELPER} rec-v {IN} {OUT} <<'EOF'
   {"rid": "<rid of the current item>", "answer": "<English noun>", "referent_clear": "yes|no", "note": "<one English sentence>"}
   EOF
   ```
   - The JSON must be single-line valid JSON; the `<<'EOF'` heredoc syntax (with the single
     quotes) must not be changed, and the closing marker `EOF` must sit on its own line.
   - A row counts as recorded only when the output contains `OK recorded 1`; the next item is
     printed right after it (go back to step 1 and process it); if the output is `ERROR`,
     correct the problem as prompted and resend the current item. You must process the items
     strictly in the order the helper gives them.

**Discipline**: you may only read the images the helper hands out; apart from the commands
above, do not read or write any files, and do not look at the input file, the output file,
the working directory, or any other files; image file names are opaque identifiers and carry
no information.

In your final reply, report only: how many items you processed this run, and how many items
had referent_clear set to no.
