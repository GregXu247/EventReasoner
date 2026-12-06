"""Batch inference for evaluation on EventReasoner-24K (ms-swift + vLLM).

Reads an ms-swift eval jsonl (rendering/make_nimagenet_image_jsonl.py --mode eval), prepends the
system prompt, runs greedy generation on one event image per question and writes the input rows
plus ``completions``, ``finish_reason`` and ``prompt_tokens`` (truncation = finish_reason 'length').

Settings used for all reported numbers: temperature 0, max_tokens 1024, max_model_len 8192, bf16,
enforce_eager, mm_processor_cache_gb 0, one shard per GPU (--shard i --num-shards N).

Model-specific switches:
- --gpu-mem         vLLM gpu_memory_utilization (0.92 for the 8B/9B models and MiniCPM-V; default 0.85).
- --no-thinking     Qwen3.5 / MiniCPM-V default to thinking mode; this turns it off. With ms-swift 3.x
                    the response prefix is frozen at template init and is therefore set explicitly.
- --tp              tensor-parallel size (default 1).
- --engine-kwargs   extra vLLM EngineArgs as JSON.
- --limit N         only the first N rows of the (sharded) manifest.
ms-swift 4.x exposes the engine in swift.infer_engine, 3.x in swift.llm; both are supported.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help=">0: only first N rows of the (sharded) manifest")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-type", default=None, help="ms-swift model_type, needed when the model directory has no args.json")
    parser.add_argument("--system-prompt-file", required=True)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--gpu-mem", type=float, default=0.85)
    parser.add_argument("--engine-kwargs", default="", help="JSON, extra vLLM EngineArgs")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    args = parser.parse_args()

    import torch
    try:  # ms-swift 4.x
        from swift.infer_engine import VllmEngine
        from swift.infer_engine.protocol import InferRequest, RequestConfig
    except ImportError:  # ms-swift 3.x
        from swift.llm import VllmEngine, InferRequest, RequestConfig

    system_prompt = Path(args.system_prompt_file).read_text().strip()
    rows = [json.loads(l) for l in open(args.manifest)][args.shard :: args.num_shards]
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"shard {args.shard}/{args.num_shards}: {len(rows)} rows", flush=True)

    engine_kwargs = json.loads(args.engine_kwargs) if args.engine_kwargs else {}
    engine = VllmEngine(
        args.model,
        torch_dtype=getattr(torch, args.dtype),
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        mm_processor_cache_gb=0,
        **({"model_type": args.model_type} if args.model_type else {}),
        **({"tensor_parallel_size": args.tp} if args.tp > 1 else {}),
        **({"engine_kwargs": engine_kwargs} if engine_kwargs else {}),
    )
    tpl = getattr(engine, "template", None) or getattr(engine, "default_template", None)
    if args.no_thinking:
        tpl.enable_thinking = False
        # ms-swift 3.x freezes response_prefix at template init (4.x computes it as a property)
        if "response_prefix" in vars(tpl):
            tpl.response_prefix = tpl.template_meta.non_thinking_prefix
    print(f"template={type(tpl).__name__} enable_thinking={getattr(tpl, 'enable_thinking', None)} "
          f"response_prefix={getattr(tpl, 'response_prefix', None)!r}", flush=True)
    config = RequestConfig(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n=args.num_samples,
    )

    n_trunc = 0
    n_prompt_tok = 0
    n_resp = 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as out:
        for start in range(0, len(rows), args.batch):
            chunk = rows[start : start + args.batch]
            requests = [
                InferRequest(
                    messages=[{"role": "system", "content": system_prompt}] + r["messages"],
                    images=r.get("images") or [],
                )
                for r in chunk
            ]
            try:
                responses = engine.infer(requests, config, use_tqdm=False)
            except Exception as exc:
                print(f"chunk failed ({exc!r}), retrying per-request", flush=True)
                responses = []
                for request in requests:
                    try:
                        responses.append(engine.infer([request], config, use_tqdm=False)[0])
                    except Exception as one_exc:
                        responses.append(one_exc)
            for r, resp in zip(chunk, responses):
                record = dict(r)
                if isinstance(resp, Exception):
                    record["completions"] = []
                    record["error"] = repr(resp)
                else:
                    choice = resp.choices[0]
                    record["completions"] = [c.message.content for c in resp.choices]
                    record["finish_reason"] = choice.finish_reason
                    if choice.finish_reason == "length":
                        n_trunc += 1
                    if resp.usage and resp.usage.prompt_tokens:
                        record["prompt_tokens"] = resp.usage.prompt_tokens
                        n_prompt_tok += resp.usage.prompt_tokens
                        n_resp += 1
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"shard {args.shard}: {min(start + args.batch, len(rows))}/{len(rows)}", flush=True)
    print(f"shard {args.shard}: done -> {out_path}", flush=True)
    print(f"shard {args.shard}: truncation(length)={n_trunc} "
          f"mean_prompt_tokens={n_prompt_tok / max(1, n_resp):.1f}", flush=True)


if __name__ == "__main__":
    main()
