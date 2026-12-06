#!/usr/bin/env python3
"""Shard I/O helper for the tier-label re-check (blind tier annotation).

  python3 t_io_tier.py todo <in.jsonl> <out.jsonl>
  python3 t_io_tier.py rec  <in.jsonl> <out.jsonl> <<'EOF'
  {"qid": "...", "tier": "reasoning|spatial|recognition"}
  EOF
"""
import datetime
import fcntl
import json
import os
import sys

TIERS = ('reasoning', 'spatial', 'recognition')


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def append_rows(out_path, rows):
    if not rows:
        return
    with open(out_path, 'a', encoding='utf-8') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
        fcntl.flock(f, fcntl.LOCK_UN)


def cmd_todo(src, out):
    done = {r.get('qid') for r in read_jsonl(out)}
    todo = [r['qid'] for r in read_jsonl(src) if r['qid'] not in done]
    print(f'TODO {len(todo)}/{len(read_jsonl(src))}: ' + (' '.join(todo) if todo else '(none — all recorded)'))


def cmd_rec(inp, out):
    ins = {r['qid'] for r in read_jsonl(inp)}
    done = {r['qid'] for r in read_jsonl(out)}
    good, errors = [], []
    for raw in sys.stdin.read().splitlines():
        s = raw.strip()
        if not s or s.startswith('```'):
            continue
        try:
            o = json.loads(s)
            assert isinstance(o, dict)
        except Exception as e:  # noqa: BLE001
            errors.append(f'ERROR bad JSON line ({e}): {s[:160]}')
            continue
        qid = str(o.get('qid', '')).strip()
        tier = str(o.get('tier', '')).strip().lower()
        if qid not in ins:
            errors.append(f'ERROR unknown qid {qid!r} (not in input file)')
        elif qid in done:
            errors.append(f'ERROR qid {qid} already recorded — skip it, do not resend')
        elif tier not in TIERS:
            errors.append(f'ERROR {qid}: tier must be one of {list(TIERS)}, got {o.get("tier")!r}')
        else:
            good.append({'qid': qid, 'tier': tier, '_ts': datetime.datetime.now().isoformat(timespec='seconds')})
            done.add(qid)
    append_rows(out, good)
    for e in errors:
        print(e)
    print(f'OK recorded {len(good)}; progress {len(done)}/{len(ins)}')
    sys.exit(1 if errors else 0)


def main():
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == 'todo':
        cmd_todo(a[1], a[2])
    elif len(a) == 3 and a[0] == 'rec':
        cmd_rec(a[1], a[2])
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == '__main__':
    main()
