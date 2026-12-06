#!/usr/bin/env python3
"""Convert an EventReasoner-24K manifest into ms-swift jsonl with ONE event image per question.

  messages: user "<image>\\n{question}\\nAnswer with the object category name."
            (+ assistant "<answer>{answer}</answer>" for --mode sft)
  images:   [rendered event image from render_nimagenet_image.py]
  solution, data_type "nimagenet_l1", wnid, qa_id (= manifest qid), type (tier:
  spatial/recognition/reasoning), image_path (ImageNet JPEG), event_npz_path (N-ImageNet npz).

    python3 make_nimagenet_image_jsonl.py --manifest data/eventreasoner24k_val.jsonl \
        --image-root /path/to/event_images --imagenet-root /path/to/imagenet \
        --nimagenet-root /path/to/N-ImageNet --mode eval --out val_image.jsonl
"""
import argparse
import json
from pathlib import Path

INSTRUCTION = "Answer with the object category name."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="EventReasoner-24K jsonl")
    ap.add_argument("--image-root", required=True, help="output root of render_nimagenet_image.py")
    ap.add_argument("--imagenet-root", required=True, help="ImageNet root (prefix of the imagenet_image field)")
    ap.add_argument("--nimagenet-root", required=True, help="N-ImageNet root (prefix of the nimagenet_event field)")
    ap.add_argument("--mode", choices=["sft", "eval"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    rows, seen = [], set()
    for line in open(args.manifest, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        npz = Path(r["nimagenet_event"])
        img = (Path(args.image_root) / npz.parent.parent.name / npz.parent.name / f"{npz.stem}.png").resolve()
        if not img.exists():
            raise SystemExit(f"missing rendered image {img}")
        if r["qid"] in seen:
            raise SystemExit(f"duplicate qid {r['qid']}")
        seen.add(r["qid"])
        messages = [{"role": "user", "content": f"<image>\n{r['question']}\n{INSTRUCTION}"}]
        if args.mode == "sft":
            messages.append({"role": "assistant", "content": f"<answer>{r['answer']}</answer>"})
        rows.append({"messages": messages, "images": [str(img)], "solution": r["answer"],
                     "data_type": "nimagenet_l1", "wnid": r["wnid"], "qa_id": r["qid"], "type": r["tier"],
                     "image_path": str(Path(args.imagenet_root) / r["imagenet_image"]),
                     "event_npz_path": str(Path(args.nimagenet_root) / r["nimagenet_event"])})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"out": str(out), "rows": len(rows), "classes": len({r["wnid"] for r in rows})}))


if __name__ == "__main__":
    main()
