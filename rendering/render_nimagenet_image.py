#!/usr/bin/env python3
"""Render each N-ImageNet recording as ONE event image.

The whole recording (all events, ~50 ms) is accumulated into a single polarity frame at the
native sensor resolution (640x480) and saved as a lossless PNG.

Colouring: per-pixel event counts are split by polarity, log1p-compressed, normalised by the
99.5th percentile of the non-zero values (shared between polarities) and mapped to
R = positive, G = 0.25 * max(pos, neg), B = negative.

Input manifests are EventReasoner-24K jsonl files (field ``nimagenet_event`` = npz path relative
to the N-ImageNet root). Output: <out-root>/<split>/<wnid>/<stem>.png + <stem>.json
(event count, duration). Existing png+json pairs are skipped.

    python3 render_nimagenet_image.py \
        --manifest data/eventreasoner24k_val.jsonl --manifest data/eventreasoner24k_train.jsonl \
        --nimagenet-root /path/to/N-ImageNet --out-root /path/to/event_images --jobs 32
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 640, 480


def iter_event_arrays(event_bins: np.ndarray) -> Iterable[np.ndarray]:
    for event_array in event_bins:
        arr = np.asarray(event_array)
        if arr.size:
            yield arr


def infer_sensor_size(event_bins: np.ndarray) -> Tuple[int, int]:
    max_x = -1
    max_y = -1
    for arr in iter_event_arrays(event_bins):
        max_x = max(max_x, int(arr["x"].max()))
        max_y = max(max_y, int(arr["y"].max()))
    if max_x < 0 or max_y < 0:
        raise ValueError("event_bins contains no events")
    return max_x + 1, max_y + 1


def render_event_bins_to_rgb(
    event_bins: np.ndarray,
    width: int | None = None,
    height: int | None = None,
    percentile: float = 99.5,
) -> np.ndarray:
    """Accumulate events (fields x, y, p) into an (H, W, 3) uint8 polarity image."""
    if width is None or height is None:
        inferred_width, inferred_height = infer_sensor_size(event_bins)
        width = width or inferred_width
        height = height or inferred_height

    pos = np.zeros((height, width), dtype=np.float32)
    neg = np.zeros((height, width), dtype=np.float32)

    event_count = 0
    for arr in iter_event_arrays(event_bins):
        xs = arr["x"].astype(np.int64)
        ys = arr["y"].astype(np.int64)
        ps = arr["p"].astype(np.int64)
        mask = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        if not np.any(mask):
            continue
        xs = xs[mask]
        ys = ys[mask]
        ps = ps[mask]
        np.add.at(pos, (ys[ps == 1], xs[ps == 1]), 1.0)
        np.add.at(neg, (ys[ps == 0], xs[ps == 0]), 1.0)
        event_count += int(mask.sum())

    if event_count == 0:
        raise ValueError("event_bins contains no in-frame events")

    pos = np.log1p(pos)
    neg = np.log1p(neg)
    scale_source = np.concatenate([pos[pos > 0], neg[neg > 0]])
    scale = float(np.percentile(scale_source, percentile)) if scale_source.size else 1.0
    scale = max(scale, 1e-6)
    pos = np.clip(pos / scale, 0.0, 1.0)
    neg = np.clip(neg / scale, 0.0, 1.0)

    image = np.zeros((height, width, 3), dtype=np.float32)
    image[..., 0] = pos
    image[..., 1] = 0.25 * np.maximum(pos, neg)
    image[..., 2] = neg
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def wrap_event_array_as_bins(events: np.ndarray) -> np.ndarray:
    wrapped = np.empty(1, dtype=object)
    wrapped[0] = events
    return wrapped


def image_path(out_root, npz_path) -> Path:
    """<out_root>/<split>/<wnid>/<stem>.png for an npz at .../<split>/<wnid>/<stem>.npz."""
    p = Path(npz_path)
    return Path(out_root) / p.parent.parent.name / p.parent.name / f"{p.stem}.png"


def render_one(job):
    npz, out_root = job
    out = image_path(out_root, npz)
    meta_path = out.with_suffix(".json")
    if out.exists() and meta_path.exists():
        return npz, "skip"
    try:
        events = np.load(npz)["event_data"]
        frame = render_event_bins_to_rgb(wrap_event_array_as_bins(events), width=WIDTH, height=HEIGHT)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(out, optimize=True)
        t = events["t"].astype(np.int64)
        meta_path.write_text(json.dumps({"source_npz": npz, "width": WIDTH, "height": HEIGHT,
                                         "num_events": int(len(events)),
                                         "duration_us": int(t.max() - t.min())}) + "\n")
        return npz, "ok"
    except Exception as exc:  # report, never silently drop
        return npz, f"error: {exc!r}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append", required=True,
                    help="EventReasoner-24K jsonl (repeatable)")
    ap.add_argument("--nimagenet-root", required=True, help="root of the N-ImageNet npz recordings")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--jobs", type=int, default=32)
    args = ap.parse_args()
    root = Path(args.nimagenet_root)
    npzs = sorted({str(root / json.loads(l)["nimagenet_event"])
                   for m in args.manifest for l in open(m, encoding="utf-8") if l.strip()})
    missing = [p for p in npzs if not Path(p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} npz missing, e.g. {missing[:3]}")
    stats = {"ok": 0, "skip": 0, "error": 0}
    with ProcessPoolExecutor(args.jobs) as ex:
        for i, (npz, status) in enumerate(ex.map(render_one, [(p, args.out_root) for p in npzs], chunksize=16), 1):
            key = status if status in stats else "error"
            stats[key] += 1
            if key == "error":
                print(f"ERROR {npz}: {status}", file=sys.stderr)
            if i % 2000 == 0:
                print(f"progress {i}/{len(npzs)} {stats}", flush=True)
    print(json.dumps({"total": len(npzs), **stats}))
    if stats["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
