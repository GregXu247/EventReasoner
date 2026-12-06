#!/usr/bin/env python3
"""Shard I/O helper for the referent check (refcheck-vision-v1 / refcheck-judge-v1).

  python3 refcheck_io.py next  IN OUT          vision answerer: print the next unrecorded item (rid, image_path, question)
  python3 refcheck_io.py rec-v IN OUT < JSON   vision answerer: record 1 item and print the next one
  python3 refcheck_io.py todo  IN OUT          judge: list rids not yet recorded
  python3 refcheck_io.py rec-j IN OUT < JSONL  judge: record up to 10 rows
"""
import json
import os
import sys


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def append(p, rows):
    with open(p, 'a', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def pending(inp, out):
    done = {r['rid'] for r in read_jsonl(out)}
    return [r for r in read_jsonl(inp) if r['rid'] not in done]


def show_next(inp, out):
    p = pending(inp, out)
    if not p:
        print('ALL DONE')
        return
    r = p[0]
    print(f'NEXT ({len(p)} left)\nrid: {r["rid"]}\nimage_path: {r["image_path"]}\nquestion: {r["question"]}')


def parse_lines(text):
    rows = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        rows.append(json.loads(ln))
    return rows


def rec_v(inp, out, text):
    ids = {r['rid'] for r in read_jsonl(inp)}
    done = {r['rid'] for r in read_jsonl(out)}
    try:
        rows = parse_lines(text)
    except json.JSONDecodeError as ex:
        print(f'ERROR invalid JSON: {ex}')
        return
    if len(rows) != 1:
        print('ERROR send exactly one JSON line')
        return
    r = rows[0]
    p = pending(inp, out)
    errs = []
    if r.get('rid') not in ids:
        errs.append('unknown rid')
    elif r['rid'] in done:
        errs.append('rid already recorded')
    elif p and r['rid'] != p[0]['rid']:
        errs.append(f'process items in order; current item is {p[0]["rid"]}')
    a = r.get('answer')
    if not isinstance(a, str) or not a.strip() or len(a) > 60:
        errs.append('answer must be a short non-empty noun phrase (<= 60 chars)')
    if r.get('referent_clear') not in ('yes', 'no'):
        errs.append('referent_clear must be "yes" or "no"')
    if not isinstance(r.get('note'), str):
        errs.append('note must be a string')
    if errs:
        print('ERROR ' + '; '.join(errs))
        return
    append(out, [dict(rid=r['rid'], answer=a.strip(), referent_clear=r['referent_clear'], note=r['note'].strip())])
    print('OK recorded 1')
    show_next(inp, out)


def rec_j(inp, out, text):
    ids = {r['rid'] for r in read_jsonl(inp)}
    done = {r['rid'] for r in read_jsonl(out)}
    try:
        rows = parse_lines(text)
    except json.JSONDecodeError as ex:
        print(f'ERROR invalid JSON: {ex}')
        return
    if not rows or len(rows) > 10:
        print('ERROR send 1-10 JSON lines')
        return
    ok, bad = [], []
    for r in rows:
        e = []
        if r.get('rid') not in ids:
            e.append('unknown rid')
        elif r['rid'] in done or r['rid'] in {x['rid'] for x in ok}:
            e.append('already recorded')
        if r.get('verdict') not in ('same', 'different', 'unclear'):
            e.append('verdict must be same|different|unclear')
        if not isinstance(r.get('reason'), str):
            e.append('reason must be a string')
        if e:
            bad.append(f'{r.get("rid")}: {"; ".join(e)}')
        else:
            ok.append(dict(rid=r['rid'], verdict=r['verdict'], reason=r['reason'].strip()))
    append(out, ok)
    print(f'OK recorded {len(ok)}' + (f'\nERROR {" | ".join(bad)}' if bad else ''))
    print(f'remaining {len(pending(inp, out))}')


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    cmd, inp, out = sys.argv[1:]
    if cmd == 'next':
        show_next(inp, out)
    elif cmd == 'todo':
        print(json.dumps([r['rid'] for r in pending(inp, out)]))
    elif cmd == 'rec-v':
        rec_v(inp, out, sys.stdin.read())
    elif cmd == 'rec-j':
        rec_j(inp, out, sys.stdin.read())
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == '__main__':
    main()
