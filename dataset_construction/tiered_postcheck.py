#!/usr/bin/env python3
"""Post-generation checks on an accepted batch: full fabrication check, tier-label re-check, final assembly.

Operates on the state of a batch created with tiered_pipeline.py (same --out / path options), after
generation and blind checking have settled (items are 'accepted' or 'failed'). This script does not call
any model: it writes shard input files and reads shard output files produced by your LLM workers (STAGES.md).

Subcommands:
  fab-build   --stage A|B|C|C2 [--shard-size 20] [--append]   build fabrication-check shards
  fab-ingest  --stage S                                       read <shard>.out.jsonl results into the state
  fab-settle                                                  removal rule (see below); removed items -> OUT/removed_fabcheck.jsonl
  tier-build  --stage 1|2 [--shard-size 50] [--append]        build tier-label re-check shards (text only)
  tier-ingest --stage 1|2
  tier-settle                                                 final tier label per question
  dispatch    --kind fab|tier --stage S [--incomplete-only]   print one worker instruction per shard as JSON (LLM hand-off point)
  finalize                                                    write <prefix>_final.jsonl with final type, type_gen, fabcheck fields

Fabrication check stages: A runs on all accepted items; B re-checks the items A failed; C arbitrates items where
exactly one of A, B failed at question level (question_supported != yes or refers_to_answer != yes); C2 covers items
that need arbitration but were not covered by C. An item is removed when at least 2 votes fail at question level;
items failing only on evidence are kept and flagged.

Tier re-check: stage 1 labels every final question blind (text only); stage 2 re-labels the questions whose
stage-1 label differs from the generator's. Final label = generator label if it equals stage 1, otherwise the
majority of (generator, stage 1, stage 2); a three-way split keeps the generator label.

Global path options are the same as tiered_pipeline.py (--out ...); the batch name only seeds shard shuffling:
  --batch-name / TIERED_BATCH (default 'batch')
"""
import argparse
import collections
import json
import os
import random
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import tiered_pipeline as tp  # noqa: E402

TIER_DISPATCH = os.path.join(SCRIPT_DIR, 'prompts', 'TIER_DISPATCH.md')
TIER_HELPER = os.path.join(SCRIPT_DIR, 't_io_tier.py')
TIERS = tp.TIERS
SEED = tp.SEED
BATCH = os.environ.get('TIERED_BATCH', 'batch')
FAB_STAGES = ('A', 'B', 'C', 'C2')
read_jsonl, write_jsonl, dump_json, sha256, now, P = tp.read_jsonl, tp.write_jsonl, tp.dump_json, tp.sha256, tp.now, tp.P


def qfail(v):
    """Question-level failure: verdict=fail and (question not fully visible or does not refer to the answer).
    A failure only in the evidence sentence does not count."""
    return v is not None and v['verdict'] == 'fail' and (v['question_supported'] != 'yes' or v['refers_to_answer'] != 'yes')


def fab_votes(ff, q):
    return [ff[s][q] for s in FAB_STAGES if q in ff.get(s, {})]


def final_items(st):
    """Currently accepted items (passed the blind check, not removed): (item_key, item, attempt)."""
    out = []
    for k, it in sorted(st['items'].items(), key=lambda kv: (kv[1]['class_idx'], kv[0])):
        if it['status'] == 'accepted':
            out.append((k, it, st['attempts'][it['final']]))
    return out


# ----------------------------------------------------------------------------- full fabrication check
def cmd_fab_build(args):
    st = tp.load_state()
    ff = st.setdefault('fabfull', dict(A={}, B={}, C={}, built={}, removed={}))
    ff.setdefault('C2', {})
    s = args.stage
    if s in ff['built'] and not args.append:
        sys.exit(f'stage {s} already built (use --append to add items not yet in this stage)')
    if args.append and s not in ff['built']:
        sys.exit(f'stage {s} not built yet; --append only extends an existing stage')
    if s == 'A':
        pool = [(k, it, a) for k, it, a in final_items(st)]
    elif s == 'B':
        pool = [(k, it, a) for k, it, a in final_items(st) if ff['A'].get(a['qid'], {}).get('verdict') == 'fail']
    else:
        # C: arbitrate when exactly 1 of A, B failed at question level; C2 = items needing arbitration not covered by C
        def need_c(q):
            ra, rb = ff['A'].get(q), ff['B'].get(q)
            return ra is not None and ra['verdict'] == 'fail' and rb is not None and (qfail(ra) + qfail(rb)) == 1
        pool = [(k, it, a) for k, it, a in final_items(st) if need_c(a['qid'])
                and (s == 'C' or a['qid'] not in ff.get('C', {}))]
    prev = ff['built'].get(s, dict(n=0, shards=[]))
    if args.append:  # only add items that no shard of this stage has; built shards and results are untouched
        have = {r['item_id'] for sh in prev['shards']
                for r in read_jsonl(P('shards', f'fab{s}', f'{sh["id"]}.manifest.jsonl'))}
        pool = [(k, it, a) for k, it, a in pool if f'F-{a["qid"]}' not in have]
    tpl = tp.fab_template()
    rows = []
    for k, it, a in pool:
        g = a['gen']
        p = (tpl.replace('{lemma}', it['lemma']).replace('{type}', g['type'])
                .replace('{question}', g['question']).replace('{evidence}', g['evidence']))
        rows.append(dict(item_id=f'F-{a["qid"]}', image_path=it['image_path'], prompt=p))
    n_app = len(prev.get('appends', [])) + 1 if args.append else 0
    random.Random(f'{SEED}:{BATCH}:fab{s}' + (f':append{n_app}' if args.append else '')).shuffle(rows)
    os.makedirs(P('shards', f'fab{s}'), exist_ok=True)
    shards = list(prev['shards']) if args.append else []
    new = []
    for i in range(0, len(rows), args.shard_size):
        sid = f'fab{s}_{len(shards):03d}'
        write_jsonl(P('shards', f'fab{s}', f'{sid}.manifest.jsonl'), rows[i:i + args.shard_size])
        shards.append(dict(id=sid, n=len(rows[i:i + args.shard_size])))
        new.append(shards[-1])
    if args.append:
        prev['shards'] = shards
        prev['n'] += len(rows)
        prev.setdefault('appends', []).append(dict(at=now(), n=len(rows), shards=[x['id'] for x in new]))
        ff['built'][s] = prev
    else:
        ff['built'][s] = dict(at=now(), n=len(rows), shards=shards)
    tp.save_state(st)
    print(f'fab stage {s}{" (append)" if args.append else ""}: {len(rows)} items -> {len(new)} shards {[x["id"] for x in new]}')


def cmd_fab_ingest(args):
    st = tp.load_state()
    ff = st['fabfull']
    s = args.stage
    ff.setdefault(s, {})
    got = 0
    for sh in ff['built'][s]['shards']:
        for r in read_jsonl(P('shards', f'fab{s}', f'{sh["id"]}.out.jsonl')):
            q = r['item_id'][2:]
            ff[s][q] = {k: r[k] for k in ('question_supported', 'evidence_supported', 'refers_to_answer', 'verdict',
                                          'tier_ok', 'reason', '_ts')}
            got += 1
    tp.save_state(st)
    v = collections.Counter(x['verdict'] for x in ff[s].values())
    print(f'fab {s}: {got}/{ff["built"][s]["n"]} recorded; verdicts {dict(v)}')
    if got < ff['built'][s]['n']:
        print('INCOMPLETE')


def removed_row(it, qid, code, reason, detail):
    return dict(image_path=it['image_path'], wnid=it['wnid'], lemma=it['lemma'], img_sha256=it['img_sha256'],
                split='val' if (tp.IMG_VAL and it['image_path'].startswith(tp.IMG_VAL + '/')) else 'train',
                batch=BATCH, qid=qid, reason_code=code, reason=reason, detail=detail, added=now())


def cmd_fab_settle(args):
    """Removal rule: at least 2 of the A/B/C(/C2) votes fail at question level (qfail); evidence-only failures are kept and flagged."""
    st = tp.load_state()
    ff = st['fabfull']
    for s in FAB_STAGES:
        if s in ff['built'] and len(ff.get(s, {})) < ff['built'][s]['n']:
            sys.exit(f'stage {s} incomplete')
    # idempotent: first undo removals made by this rule earlier
    for it in st['items'].values():
        if it['status'] == 'removed' and it.get('fail_reason') == 'fabcheck_majority_fail':
            it['status'], it['fail_reason'] = 'accepted', None
    by_qid = {a['qid']: (k, it, a) for k, it, a in final_items(st)}
    rows, removed, flagged = [], {}, {}
    for q, ra in ff['A'].items():
        if ra['verdict'] != 'fail' or q not in by_qid:
            continue
        rb = ff['B'].get(q)
        if rb is None:
            sys.exit(f'{q}: A fail but no B verdict')
        if qfail(ra) + qfail(rb) == 1 and q not in ff.get('C', {}) and q not in ff.get('C2', {}):
            sys.exit(f'{q}: needs C (exactly one question-level fail among A/B) but no C/C2 verdict')
        votes = fab_votes(ff, q)
        n_q = sum(qfail(v) for v in votes)
        n_fail = sum(v['verdict'] == 'fail' for v in votes)
        flags = sorted({f for v in votes if v['verdict'] == 'fail' for f, bad in (
            ('question_not_supported', v['question_supported'] != 'yes'),
            ('evidence_not_supported', v['evidence_supported'] != 'yes'),
            ('not_referring_answer', v['refers_to_answer'] != 'yes')) if bad})
        k, it, a = by_qid[q]
        if n_q >= 2:
            it['status'] = 'removed'
            it['fail_reason'] = 'fabcheck_majority_fail'
            removed[q] = dict(n_qfail=n_q, n_fail=n_fail, n_votes=len(votes), flags=flags)
            rows.append(removed_row(it, q, 'fabcheck_majority_fail',
                                    f'fabrication check: {n_q} of {len(votes)} votes fail at question level ({", ".join(flags)})',
                                    dict(question=a['gen']['question'], evidence=a['gen']['evidence'], type=a['gen']['type'],
                                         reasons=[v['reason'] for v in votes if v['verdict'] == 'fail'])))
        else:
            flagged[q] = dict(n_qfail=n_q, n_fail=n_fail, n_votes=len(votes), flags=flags,
                              reasons=[v['reason'] for v in votes if v['verdict'] == 'fail'])
    ff['removed'] = removed
    ff['flagged_kept'] = flagged
    ff['settled'] = now()
    ff['rule'] = 'qfail>=2 (question_supported!=yes or refers_to_answer!=yes); evidence-only fails kept & flagged'
    tp.save_state(st)
    write_jsonl(P('removed_fabcheck.jsonl'), rows)
    print(f'fab settle: removed {len(removed)}; flagged-kept {len(flagged)}')


# ----------------------------------------------------------------------------- tier relabel
def cmd_tier_build(args):
    st = tp.load_state()
    tc = st.setdefault('tierchk', dict(R1={}, R2={}, built={}, final={}))
    s = args.stage
    if s in tc['built'] and not args.append:
        sys.exit(f'tier stage {s} already built (use --append)')
    if args.append and s not in tc['built']:
        sys.exit(f'tier stage {s} not built yet')
    items = final_items(st)
    if s == '1':
        pool = [(it, a) for k, it, a in items]
    else:
        pool = [(it, a) for k, it, a in items if tc['R1'].get(a['qid']) and tc['R1'][a['qid']] != a['gen']['type']]
    prev = tc['built'].get(s, dict(n=0, shards=[]))
    if args.append:
        have = {r['qid'] for sh in prev['shards'] for r in read_jsonl(P('shards', f'tier{s}', f'{sh["id"]}.in.jsonl'))}
        pool = [(it, a) for it, a in pool if a['qid'] not in have]
    rows = [dict(qid=a['qid'], question=a['gen']['question']) for it, a in pool]
    n_app = len(prev.get('appends', [])) + 1 if args.append else 0
    random.Random(f'{SEED}:{BATCH}:tier{s}' + (f':append{n_app}' if args.append else '')).shuffle(rows)
    os.makedirs(P('shards', f'tier{s}'), exist_ok=True)
    shards = list(prev['shards']) if args.append else []
    new = []
    for i in range(0, len(rows), args.shard_size):
        sid = f'tier{s}_{len(shards):03d}'
        write_jsonl(P('shards', f'tier{s}', f'{sid}.in.jsonl'), rows[i:i + args.shard_size])
        shards.append(dict(id=sid, n=len(rows[i:i + args.shard_size])))
        new.append(shards[-1])
    if args.append:
        prev['shards'] = shards
        prev['n'] += len(rows)
        prev.setdefault('appends', []).append(dict(at=now(), n=len(rows), shards=[x['id'] for x in new]))
        tc['built'][s] = prev
    else:
        tc['built'][s] = dict(at=now(), n=len(rows), shards=shards)
    tp.save_state(st)
    print(f'tier stage {s}{" (append)" if args.append else ""}: {len(rows)} questions -> {len(new)} shards {[x["id"] for x in new]}')


def cmd_tier_ingest(args):
    st = tp.load_state()
    tc = st['tierchk']
    s = args.stage
    key = 'R' + s
    for sh in tc['built'][s]['shards']:
        for r in read_jsonl(P('shards', f'tier{s}', f'{sh["id"]}.out.jsonl')):
            tc[key][r['qid']] = r['tier']
    tp.save_state(st)
    print(f'tier {key}: {len(tc[key])}/{tc["built"][s]["n"]}', dict(collections.Counter(tc[key].values())))
    if len(tc[key]) < tc['built'][s]['n']:
        print('INCOMPLETE')


def cmd_tier_settle(args):
    st = tp.load_state()
    tc = st['tierchk']
    fin = {}
    for k, it, a in final_items(st):
        q, g = a['qid'], a['gen']['type']
        r1 = tc['R1'].get(q)
        if r1 is None:
            sys.exit(f'{q} missing R1')
        if r1 == g:
            fin[q] = dict(type=g, rule='gen=R1')
            continue
        r2 = tc['R2'].get(q)
        if r2 is None:
            sys.exit(f'{q} missing R2')
        lab, n = collections.Counter([g, r1, r2]).most_common(1)[0]
        fin[q] = dict(type=lab, rule='majority') if n >= 2 else dict(type=g, rule='three_way_split_keep_gen')
    tc['final'] = fin
    tc['settled'] = now()
    tp.save_state(st)
    ch = collections.Counter((st['attempts'][st['qids'][q]]['gen']['type'], v['type']) for q, v in fin.items())
    print('tier settle', len(fin), 'changed', sum(n for (a, b), n in ch.items() if a != b), dict(ch))


# ----------------------------------------------------------------------------- dispatch (fab/tier)
def cmd_dispatch(args):
    """Call your LLM client here: for each shard job printed, run the worker instruction in `prompt`.

    fab : worker reads <shard>.manifest.jsonl (image + pre-rendered prompt per item) and writes <shard>.out.jsonl.
    tier: worker reads <shard>.in.jsonl ({qid, question}; text only, no image) and writes <shard>.out.jsonl.
    Output row formats are given in STAGES.md; t_io.py (fab) / t_io_tier.py (tier) validate and append the rows.
    """
    st = tp.load_state()
    if args.kind == 'fab':
        built = st['fabfull']['built'][args.stage]
        tpl_path, d, suffix, helper = tp.FAB_DISPATCH, P('shards', f'fab{args.stage}'), 'manifest', tp.HELPER
    else:
        built = st['tierchk']['built'][args.stage]
        tpl_path, d, suffix, helper = TIER_DISPATCH, P('shards', f'tier{args.stage}'), 'in', TIER_HELPER
    tpl, fp = tp.dispatch_body(tpl_path)
    jobs = []
    for sh in built['shards']:
        inp = os.path.join(d, f'{sh["id"]}.{suffix}.jsonl')
        out = os.path.join(d, f'{sh["id"]}.out.jsonl')
        if args.incomplete_only and len(read_jsonl(out)) >= sh['n']:
            continue
        body = tpl.replace('{HELPER}', helper).replace('{N}', str(sh['n'])).replace('{OUT}', out)
        body = body.replace('{MANIFEST}', inp) if args.kind == 'fab' else body.replace('{IN}', inp)
        jobs.append(dict(id=sh['id'], n=sh['n'], prompt=body))
    print(json.dumps(dict(kind=args.kind, stage=args.stage, route=tp.GEN_ROUTE, dispatch_fnv=fp, shards=jobs),
                     ensure_ascii=False))


# ----------------------------------------------------------------------------- finalize
def cmd_finalize(args):
    st = tp.load_state()
    tc = st.get('tierchk', {}).get('final', {})
    ff = st.get('fabfull', {})
    tp.cmd_assemble(None)  # writes <prefix>_final.jsonl (accepted only), <prefix>_failed.jsonl, attempts_all.jsonl
    f = P(f'{tp.FILE_PREFIX}_final.jsonl')
    rows = read_jsonl(f)
    for r in rows:
        q = r['qid']
        r['type_gen'] = r['type']
        if tc:
            r['type'] = tc[q]['type']
            r['type_review'] = tc[q]['rule']
        fa = ff.get('A', {}).get(q)
        r['fabcheck'] = dict(A=fa and fa['verdict'], B=(ff.get('B', {}).get(q) or {}).get('verdict'),
                             C=(ff.get('C', {}).get(q) or ff.get('C2', {}).get(q) or {}).get('verdict'),
                             evidence_flag=q in ff.get('flagged_kept', {}), note=None)
        r['batch'] = BATCH
    write_jsonl(f, rows)
    print(BATCH, 'final', len(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    tp.add_config_args(ap)
    ap.add_argument('--batch-name', default=None)
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('fab-build'); s.add_argument('--stage', choices=['A', 'B', 'C', 'C2'], required=True)
    s.add_argument('--shard-size', type=int, default=20); s.add_argument('--append', action='store_true'); s.set_defaults(f=cmd_fab_build)
    s = sp.add_parser('fab-ingest'); s.add_argument('--stage', choices=['A', 'B', 'C', 'C2'], required=True); s.set_defaults(f=cmd_fab_ingest)
    s = sp.add_parser('fab-settle'); s.set_defaults(f=cmd_fab_settle)
    s = sp.add_parser('tier-build'); s.add_argument('--stage', choices=['1', '2'], required=True)
    s.add_argument('--shard-size', type=int, default=50); s.add_argument('--append', action='store_true'); s.set_defaults(f=cmd_tier_build)
    s = sp.add_parser('tier-ingest'); s.add_argument('--stage', choices=['1', '2'], required=True); s.set_defaults(f=cmd_tier_ingest)
    s = sp.add_parser('tier-settle'); s.set_defaults(f=cmd_tier_settle)
    s = sp.add_parser('dispatch'); s.add_argument('--kind', choices=['fab', 'tier'], required=True)
    s.add_argument('--stage', required=True); s.add_argument('--incomplete-only', action='store_true'); s.set_defaults(f=cmd_dispatch)
    s = sp.add_parser('finalize'); s.set_defaults(f=cmd_finalize)
    a = ap.parse_args()
    tp.apply_config(a)
    if a.batch_name:
        global BATCH
        BATCH = a.batch_name
    a.f(a)


if __name__ == '__main__':
    main()
