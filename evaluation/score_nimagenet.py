#!/usr/bin/env python3
"""Score EventReasoner-24K predictions (exact category name with an alias rule).

Answer text = first <answer>...</answer> of the completion (case-insensitive, multi-line),
else the whole completion stripped.

Alias rule: strip parentheses and anything after the first comma (Latin names), normalise
(lowercase, non-alphanumerics to single spaces); a reply is correct iff it equals a gold alias,
or a gold alias occurs in the reply on word boundaries (``dark-eyed junco`` contains ``junco``).
Gold aliases = the manifest answer and the ImageNet class-index name of the wnid
(underscores as spaces).

Input rows are inference outputs (infer_baselines.py) with fields qa_id, wnid, solution, type,
completions, finish_reason, error.

    python3 score_nimagenet.py --glob 'val_shard*.jsonl' --out score.json [--rows scored.jsonl]
"""
import argparse
import glob
import json
import re
from pathlib import Path

CLASS_INDEX = Path(__file__).resolve().parent / "imagenet_class_index.json"


def extract_answer(text: object) -> str:
    """First <answer>...</answer> content, else the whole stripped text."""
    content = "" if text is None else str(text)
    match = re.search(r"<answer>(.*?)</answer>", content, flags=re.IGNORECASE | re.DOTALL)
    if match is not None:
        return match.group(1).strip()
    return content.strip()


def norm(text: str) -> str:
    text = re.sub(r"\([^)]*\)", " ", text or "")
    text = text.split(",")[0]
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def is_correct(reply: str, aliases) -> bool:
    r = norm(reply)
    if not r:
        return False
    padded = f" {r} "
    return any(a and (r == a or f" {a} " in padded) for a in aliases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows")
    args = ap.parse_args()
    names = {w: n.replace("_", " ") for w, n in json.load(open(CLASS_INDEX)).values()}
    rows = [json.loads(l) for f in sorted(glob.glob(args.glob)) for l in open(f) if l.strip()]
    if not rows:
        raise SystemExit("no rows")
    if len({r["qa_id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate qa_id across shards")
    scored = []
    for r in rows:
        aliases = {norm(r["solution"]), norm(names.get(r["wnid"], ""))} - {""}
        reply = extract_answer(r["completions"][0]) if r.get("completions") else ""
        scored.append({"qa_id": r["qa_id"], "wnid": r["wnid"], "solution": r["solution"], "type": r.get("type"),
                       "reply": reply, "correct": is_correct(reply, aliases), "empty": not norm(reply),
                       "truncated": r.get("finish_reason") == "length", "error": bool(r.get("error"))})
    n = len(scored)
    summary = {"rows": n, "classes": len({s["wnid"] for s in scored}),
               "accuracy": sum(s["correct"] for s in scored) / n,
               "empty_or_unparsed": sum(s["empty"] for s in scored),
               "truncated": sum(s["truncated"] for s in scored),
               "errors": sum(s["error"] for s in scored),
               "glob": args.glob}
    types = sorted({s["type"] for s in scored if s["type"]})
    if types:  # per-tier accuracy
        summary["by_type"] = {t: {"n": sum(s["type"] == t for s in scored),
                                  "accuracy": sum(s["correct"] for s in scored if s["type"] == t)
                                  / sum(s["type"] == t for s in scored)} for t in types}
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    if args.rows:
        with open(args.rows, "w") as f:
            for s in scored:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
