# EventReasoner-24K

EventReasoner-24K contains 24,000 questions on N-ImageNet event recordings. Each question refers to a target object through contextual, functional, or spatial cues, and its answer is the ImageNet category label of the recording.

| File | Questions | Reasoning | Spatial | Recognition |
|---|---:|---:|---:|---:|
| `eventreasoner24k_train.jsonl` | 20,000 | 2,719 | 12,507 | 4,774 |
| `eventreasoner24k_val.jsonl` | 4,000 | 509 | 2,597 | 894 |

Both splits cover all 1,000 ImageNet classes.

## Record format

One JSON object per line:

```json
{
  "qid": "T10Q29409",
  "split": "train",
  "tier": "spatial",
  "question": "What creature is hovering just above the pile of stones?",
  "answer": "tench",
  "wnid": "n01440764",
  "imagenet_image": "train/n01440764/n01440764_172.JPEG",
  "nimagenet_event": "train/n01440764/n01440764_172.npz"
}
```

| Field | Meaning |
|---|---|
| `qid` | Question ID |
| `split` | `train` or `val` |
| `tier` | `reasoning`, `spatial`, or `recognition` |
| `question` | Question text |
| `answer` | Category name used as the verifiable answer |
| `wnid` | ImageNet WordNet ID of the category |
| `imagenet_image` | Path of the source image, relative to the ImageNet (ILSVRC2012) root |
| `nimagenet_event` | Path of the event recording, relative to the N-ImageNet root |

The event recordings and images are referenced by path. Obtain them from [N-ImageNet](https://github.com/82magnolia/n_imagenet) and [ImageNet](https://www.image-net.org/), then render the event images with `rendering/` as described in the main README.

## License

The question text and annotations in this directory are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). N-ImageNet and ImageNet data remain under their original terms.
