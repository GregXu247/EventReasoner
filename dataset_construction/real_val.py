#!/usr/bin/env python3
"""Validation-set construction from ImageNet-ReaL labels, and the referent check.

ImageNet-ReaL gives, for every ImageNet val image, the set of valid classes. A validation question is kept only
if the image's class is in its ReaL set; images whose ReaL set does not contain the original label (label_wrong)
or is empty (no_valid_label) are excluded. Images whose ReaL set is exactly the target class are preferred when
topping up; images with a larger set that contains the class come second.

ReaL matching rule: ILSVRC2012_val_{n}.JPEG corresponds to real[n-1]; class indices refer to the sorted list of the
1000 wnid directories under the ImageNet val root. The ReaL file is a JSON list of 50000 lists of class indices.

Subcommands:
  check <val.jsonl>                       ReaL consistency of a question file (ok / label_wrong / no_valid_label), per-class counts
  build-exclusion --out FILE              list every ImageNet val image whose ReaL set does not contain its label
  filter <val.jsonl> --out-kept F --out-removed F
                                          split a question file into ReaL-consistent rows and removed rows
  sample --name NAME [--per-class N] ...  pick top-up val images (ReaL-consistent, unused) for classes that lack questions
  ref-build  --val FILE --out-dir DIR     referent check, step 1: shards for the vision answerer (opaque image names)
  ref-judge-build --out-dir DIR           step 2: shards for the judge (needs all vision outputs)
  ref-flags  --out-dir DIR                step 3: flagged list flagged.jsonl / flagged.html / contact sheets (no question is deleted)
  ref-dispatch --out-dir DIR --kind refv|refj [--incomplete-only]
                                          print one worker instruction per shard as JSON (LLM hand-off point)
  verify <val.jsonl>                      checks of a final validation file

Paths: ImageNet val root (--imagenet-val / IMAGENET_VAL), N-ImageNet val event root (--nimagenet-val / NIMAGENET_VAL),
ReaL file (--real-json / REAL_JSON; optional --real-sha256 / REAL_SHA256 to verify it), plus the global options of
tiered_pipeline.py (--class-index, --scaffold, ...).
"""
import argparse
import collections
import json
import os
import random
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiered_pipeline as tp  # noqa: E402

read_jsonl, write_jsonl, dump_json, sha256, now = tp.read_jsonl, tp.write_jsonl, tp.dump_json, tp.sha256, tp.now
SCRIPT_DIR = tp.SCRIPT_DIR
SEED = tp.SEED
REAL = os.environ.get('REAL_JSON')
REAL_SHA = os.environ.get('REAL_SHA256')
VISION_DISPATCH = os.path.join(SCRIPT_DIR, 'prompts', 'REFCHECK_VISION_DISPATCH.md')
JUDGE_DISPATCH = os.path.join(SCRIPT_DIR, 'prompts', 'REFCHECK_JUDGE_DISPATCH.md')
REFCHECK_HELPER = os.path.join(SCRIPT_DIR, 'refcheck_io.py')
TARGET = 4          # default number of validation questions per class

_real = None
_W = None


def real_db():
    global _real, _W
    if _real is None:
        tp.require(IMG_VAL='--imagenet-val')
        if not REAL:
            raise SystemExit('missing required option: --real-json (or $REAL_JSON)')
        if REAL_SHA:
            assert sha256(REAL) == REAL_SHA, 'ReaL file hash mismatch'
        _real = json.load(open(REAL))
        _W = sorted(d for d in os.listdir(tp.IMG_VAL) if d.startswith('n'))
        assert len(_W) == 1000 and len(_real) == 50000
    return _real, _W


def real_wnids(image_path):
    real, W = real_db()
    m = re.search(r'ILSVRC2012_val_(\d+)', image_path)
    assert m and image_path.startswith(tp.IMG_VAL + '/'), image_path
    return [W[i] for i in real[int(m.group(1)) - 1]]


def real_cat(row):
    ws = real_wnids(row['image_path'])
    if not ws:
        return 'no_valid_label', ws
    return ('ok' if row['wnid'] in ws else 'label_wrong'), ws


def jpeg_pool(root, wnid):
    return [f'{root}/{wnid}/{f}' for f in sorted(os.listdir(f'{root}/{wnid}')) if f.endswith('.JPEG')]


def image_set(paths):
    s = set()
    for p in paths:
        for r in read_jsonl(p):
            if r.get('image_path'):
                s.add(r['image_path'])
    return s


def sample_rows(picks, scaff, order):
    rows = []
    for w, img in picks:
        rows.append(dict(item_id=f'I-{w}', wnid=w, lemma=scaff[w]['lemma'], class_idx=order.index(w), image_path=img,
                         event_npz_path=tp.npz_for(img), img_sha256=sha256(img)))
    return rows


# --------------------------------------------------------------------------- check / exclusion / filter
def cmd_check(args):
    rows = read_jsonl(args.file)
    cats = collections.Counter()
    bad = []
    for r in rows:
        c, ws = real_cat(r)
        cats[c] += 1
        if c != 'ok':
            bad.append(dict(qid=r['qid'], wnid=r['wnid'], cat=c, real=ws))
    order, _ = tp.class_order()
    per = collections.Counter(r['wnid'] for r in rows)
    out = dict(file=args.file, sha256=sha256(args.file), n=len(rows), cats=dict(cats),
               real_ok_pct=round(100 * cats['ok'] / max(1, len(rows)), 2),
               per_class_dist=dict(sorted(collections.Counter(per.get(w, 0) for w in order).items())),
               qid_unique=len({r['qid'] for r in rows}) == len(rows),
               img_unique=len({r['img_sha256'] for r in rows}) == len(rows), bad=bad[:20])
    print(json.dumps(out, ensure_ascii=False))


def cmd_build_exclusion(args):
    """Every ImageNet val image whose ReaL set does not contain its own label (cat: label_wrong / no_valid_label)."""
    real, W = real_db()
    rows = []
    for w in W:
        for p in jpeg_pool(tp.IMG_VAL, w):
            ws = real_wnids(p)
            if w not in ws:
                rows.append(dict(wnid=w, image=os.path.basename(p), cat='no_valid_label' if not ws else 'label_wrong',
                                 real_wnids=ws))
    write_jsonl(args.out, rows)
    print(f'wrote {args.out}: {len(rows)} excluded images', dict(collections.Counter(r['cat'] for r in rows)))


def cmd_filter(args):
    rows = read_jsonl(args.file)
    kept, removed = [], []
    for r in rows:
        c, ws = real_cat(r)
        if c == 'ok':
            kept.append(r)
        else:
            removed.append(dict(qid=r['qid'], batch=r.get('batch'), wnid=r['wnid'], cat=c, real=ws, image_path=r['image_path']))
    write_jsonl(args.out_kept, kept)
    write_jsonl(args.out_removed, removed)
    print(json.dumps(dict(n=len(rows), kept=len(kept), removed=len(removed),
                          by_cat=dict(collections.Counter(m['cat'] for m in removed)),
                          classes_affected=len({m['wnid'] for m in removed})), ensure_ascii=False))


# --------------------------------------------------------------------------- sample
def cmd_sample(args):
    """Top-up sampling for validation classes that have fewer than --target questions.

    --current FILE      JSONL of the current valid validation questions (rows with wnid); per-class shortage = target - count
    --exclude FILE      JSONL (repeatable) with image_path rows that must not be reused (earlier samples, removed items, ...)
    Existing validation lists given as --val-sets / --prior-train-sets (tiered_pipeline options) are also excluded by path
    and content hash. Candidates are ImageNet val images of the class with an event npz whose ReaL set contains the class:
    first those whose ReaL set is exactly [class] ('single', shuffled with Random(f'{SEED}:real:{name}:{wnid}:single')),
    then those with a larger set ('multi', shuffled with ':multi').
    """
    tp.require(EV_VAL='--nimagenet-val')
    real_db()
    name = args.name
    out = args.out or f'{name}.jsonl'
    if os.path.exists(out):
        sys.exit(f'{out} exists')
    order, _ = tp.class_order()
    scaff = tp.load_scaffold()
    have = collections.Counter(r['wnid'] for p in (args.current or []) for r in read_jsonl(p))
    ex_paths = [p for p in (args.exclude or []) if os.path.exists(p)]
    # hard filter: existing validation lists and previously used / removed images (ReaL-disputed images are excluded
    # implicitly: only images whose ReaL set contains the class are candidates below)
    excl = image_set([p for p in tp.VAL_SETS if os.path.exists(p)]) | image_set(ex_paths)
    forbid = {sha256(p) for p in image_set([q for q in tp.VAL_SETS + tp.PRIOR_TRAIN_SETS + ex_paths if os.path.exists(q)])
              if os.path.isfile(p)}
    picks, tiers, short = [], {}, {}
    for w in order:
        need = args.target - have[w]
        if need <= 0:
            continue
        want = max(need, args.per_class) if args.per_class else need
        pool = [p for p in jpeg_pool(tp.IMG_VAL, w) if p not in excl and os.path.isfile(tp.npz_for(p))]
        single = [p for p in pool if real_wnids(p) == [w]]
        multi = [p for p in pool if w in real_wnids(p) and len(real_wnids(p)) > 1]
        random.Random(f'{SEED}:real:{name}:{w}:single').shuffle(single)
        random.Random(f'{SEED}:real:{name}:{w}:multi').shuffle(multi)
        got = 0
        for tier, lst in (('single', single), ('multi', multi)):
            for img in lst:
                if got == want:
                    break
                h = sha256(img)
                if h in forbid:
                    continue
                forbid.add(h)
                picks.append((w, img))
                tiers[img] = tier
                got += 1
        if got < want:
            short[w] = dict(need=need, want=want, got=got)
    rows = sample_rows(picks, scaff, order)
    seen = collections.Counter()
    for r in rows:
        seen[r['wnid']] += 1
        if seen[r['wnid']] > 1:
            r['item_id'] = f'I-{r["wnid"]}-{seen[r["wnid"]]}'
    write_jsonl(out, rows)
    side = dict(created=now(), batch=name, real_tier={r['image_path']: tiers[r['image_path']] for r in rows},
                tier_counts=dict(collections.Counter(tiers.values())), short=short, sha256=sha256(out))
    dump_json(out + '.real.json', side)
    print(name, len(rows), 'images for', len({r['wnid'] for r in rows}), 'classes; tiers', side['tier_counts'], 'short', short)


# --------------------------------------------------------------------------- referent check
def ref_load_build(d):
    return json.load(open(d + '/BUILD.json'))


def ref_source(b):
    rows = {r['qid']: r for r in read_jsonl(b['val'])}
    types = set(b['types'])
    qids = sorted(q for q, r in rows.items() if r['type'] in types and r.get('batch', '').startswith(b['batch_prefix']))
    return rows, qids


def cmd_ref_build(args):
    d = args.out_dir
    if os.path.exists(d + '/map.json'):
        sys.exit(f'{d}/map.json exists')
    b = dict(created=now(), set=args.set, val=args.val, val_sha256=sha256(args.val), types=args.types,
             batch_prefix=args.batch_prefix)
    scaff = tp.load_scaffold()
    src, qids = ref_source(b)
    b['n'] = len(qids)
    os.makedirs(d, exist_ok=True)
    dump_json(d + '/BUILD.json', b)
    rng = random.Random(f'20261025:refcheck:{args.set}')
    order = qids[:]
    rng.shuffle(order)
    os.makedirs(d + '/img', exist_ok=True)
    mp, items = {}, []
    for i, q in enumerate(order):
        r = src[q]
        rid = f'R{i:04d}'
        dst = f'{d}/img/{rid}.jpg'
        try:
            os.link(r['image_path'], dst)
        except OSError:
            shutil.copyfile(r['image_path'], dst)
        assert sha256(dst) == r['img_sha256']
        mp[rid] = dict(qid=q, wnid=r['wnid'], lemma=scaff[r['wnid']]['lemma'], gloss=scaff[r['wnid']]['gloss'],
                       image_path=r['image_path'], question=r['question'],
                       type=r['type'], batch=r.get('batch', ''), evidence=r.get('evidence', ''))
        items.append(dict(rid=rid, image_path=dst, question=r['question']))
    dump_json(d + '/map.json', mp)
    sd = d + '/shards/refv'
    os.makedirs(sd, exist_ok=True)
    shards = []
    for k in range(0, len(items), args.shard_size):
        sid = f'refv_{k // args.shard_size:03d}'
        write_jsonl(f'{sd}/{sid}.in.jsonl', items[k:k + args.shard_size])
        shards.append([sid, len(items[k:k + args.shard_size])])
    print(json.dumps(dict(dir=sd, shards=shards), ensure_ascii=False))


def cmd_ref_judge_build(args):
    d = args.out_dir
    mp = json.load(open(d + '/map.json'))
    ans = {}
    for f in sorted(os.listdir(d + '/shards/refv')):
        if f.endswith('.out.jsonl'):
            for r in read_jsonl(f'{d}/shards/refv/{f}'):
                ans[r['rid']] = r
    missing = sorted(set(mp) - set(ans))
    if missing:
        sys.exit(f'refv missing {len(missing)}: {missing[:10]}')
    rids = sorted(mp)
    random.Random('20261025:refcheck:judge').shuffle(rids)
    items = [dict(rid=rid, label=mp[rid]['lemma'], label_gloss=mp[rid]['gloss'], answer=ans[rid]['answer']) for rid in rids]
    sd = d + '/shards/refj'
    os.makedirs(sd, exist_ok=True)
    shards = []
    for k in range(0, len(items), args.shard_size):
        sid = f'refj_{k // args.shard_size:03d}'
        write_jsonl(f'{sd}/{sid}.in.jsonl', items[k:k + args.shard_size])
        shards.append([sid, len(items[k:k + args.shard_size])])
    print(json.dumps(dict(dir=sd, shards=shards), ensure_ascii=False))


def cmd_ref_dispatch(args):
    """Call your LLM client here: for each shard job printed, run the worker instruction in `prompt`.

    refv: worker reads <shard>.in.jsonl ({rid, image_path, question}) and writes <shard>.out.jsonl
          ({rid, answer, referent_clear, note}); it only sees the image and the question, not the label.
    refj: worker reads <shard>.in.jsonl ({rid, label, label_gloss, answer}) and writes <shard>.out.jsonl
          ({rid, verdict, reason}); text only.
    refcheck_io.py validates and appends the rows.
    """
    d = args.out_dir
    sub = args.kind
    tpl, fp = tp.dispatch_body(VISION_DISPATCH if sub == 'refv' else JUDGE_DISPATCH)
    jobs = []
    sd = f'{d}/shards/{sub}'
    for f in sorted(os.listdir(sd)):
        if not f.endswith('.in.jsonl'):
            continue
        inp, out = f'{sd}/{f}', f'{sd}/{f[:-len(".in.jsonl")]}.out.jsonl'
        n_in, n_done = len(read_jsonl(inp)), len(read_jsonl(out))
        if args.incomplete_only and n_done >= n_in:
            continue
        body = tpl.replace('{IN}', inp).replace('{OUT}', out).replace('{HELPER}', REFCHECK_HELPER).replace('{N}', str(n_in))
        jobs.append(dict(id=f[:-len('.in.jsonl')], n=n_in, done=n_done, prompt=body))
    print(json.dumps(dict(kind=sub, dispatch_fnv=fp, shards=jobs), ensure_ascii=False))


def ref_load(d):
    mp = json.load(open(d + '/map.json'))
    ans, jud = {}, {}
    for sub, dst in (('refv', ans), ('refj', jud)):
        sd = f'{d}/shards/{sub}'
        for f in sorted(os.listdir(sd)) if os.path.isdir(sd) else []:
            if f.endswith('.out.jsonl'):
                for r in read_jsonl(f'{sd}/{f}'):
                    assert r['rid'] not in dst, f'duplicate {sub} {r["rid"]}'
                    dst[r['rid']] = r
    return mp, ans, jud


def flag_reasons(a, j):
    """Flag conditions: the judge says 'different', or the answerer says referent_clear = no;
    a judge verdict 'unclear' (answer too vague or image unreadable) is listed too for manual review."""
    out = []
    if j['verdict'] == 'different':
        out.append('different')
    if a['referent_clear'] == 'no':
        out.append('referent_unclear')
    if j['verdict'] == 'unclear':
        out.append('judge_unclear')
    return out


def contact_sheets(flagged, d, per=12, cols=4):
    from PIL import Image, ImageDraw, ImageFont
    import textwrap
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
        bold = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 15)
    except OSError:
        font = bold = ImageFont.load_default()
    W, IH, TH = 380, 280, 150
    sd = d + '/sheets'
    os.makedirs(sd, exist_ok=True)
    for f in os.listdir(sd):
        if f.startswith('sheet_') and f.endswith('.jpg'):
            os.remove(f'{sd}/{f}')
    paths = []
    for k in range(0, len(flagged), per):
        chunk = flagged[k:k + per]
        rows_n = (len(chunk) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * W, rows_n * (IH + TH)), 'white')
        dr = ImageDraw.Draw(sheet)
        for i, x in enumerate(chunk):
            x0, y0 = (i % cols) * W, (i // cols) * (IH + TH)
            im = Image.open(x['image_path']).convert('RGB')
            im.thumbnail((W - 8, IH - 8))
            sheet.paste(im, (x0 + (W - im.width) // 2, y0 + (IH - im.height) // 2))
            ty = y0 + IH
            dr.text((x0 + 6, ty), f'#{x["idx"]} {x["qid"]}  [{",".join(x["flags"])}]', fill='black', font=bold)
            dr.text((x0 + 6, ty + 19), f'label: {x["label"]}'[:48], fill=(0, 100, 0), font=font)
            dr.text((x0 + 6, ty + 37), f'answer: {x["answer"]}'[:48], fill=(180, 0, 0), font=font)
            for li, ln in enumerate(textwrap.wrap('Q: ' + x['question'], 50)[:5]):
                dr.text((x0 + 6, ty + 56 + 17 * li), ln, fill=(40, 40, 40), font=font)
            dr.rectangle([x0, y0, x0 + W - 1, y0 + IH + TH - 1], outline=(190, 190, 190))
        p = f'{sd}/sheet_{k // per + 1:02d}.jpg'
        sheet.save(p, quality=90)
        paths.append(p)
    return paths


def flagged_html(flagged, summ, d):
    import html
    e = html.escape
    rows = []
    for x in flagged:
        rel = os.path.relpath(x['ref_image'], d)
        rows.append(
            f'<tr id="q{x["idx"]}"><td><a href="{e(rel)}"><img src="{e(rel)}" loading="lazy"></a></td><td>'
            f'<b>#{x["idx"]} {e(x["qid"])}</b> <span class="fl">{e(", ".join(x["flags"]))}</span><br>'
            f'<b>label</b>: {e(x["label"])} <span class="g">({e(x["wnid"])}; {e(x["gloss"])})</span><br>'
            f'<b>Q</b>: {e(x["question"])}<br>'
            f'<b>answer</b>: <span class="a">{e(x["answer"])}</span> | referent_clear = {e(x["referent_clear"])}<br>'
            f'<b>answerer note</b>: {e(x["note"])}<br>'
            f'<b>judge</b>: {e(x["verdict"])}: {e(x["reason"])}<br>'
            f'<span class="g">gen evidence: {e(x.get("evidence", ""))}</span><br>'
            f'<span class="g">batch {e(x["batch"])} | RGB {e(x["image_path"])}</span></td></tr>')
    doc = f'''<!doctype html><html><head><meta charset="utf-8"><title>refcheck {e(summ["set"])} flagged</title>
<style>body{{font-family:sans-serif;font-size:14px;margin:16px}}td{{vertical-align:top;padding:6px;border-bottom:1px solid #ccc}}
img{{max-width:420px;max-height:320px}}.fl{{color:#b00}}.a{{color:#b00;font-weight:bold}}.g{{color:#666;font-size:12px}}</style></head><body>
<h2>Referent check ({e(summ["set"])}): flagged list ({len(flagged)} / {summ["n"]})</h2>
<p>val {e(summ["val_sha256"][:8])}... | flag rule: {e(summ["rule"])} | list only, no question is deleted automatically.</p>
<pre>{e(json.dumps(summ["counts"], ensure_ascii=False))}</pre>
<table>{"".join(rows)}</table></body></html>'''
    with open(d + '/flagged.html', 'w', encoding='utf-8') as f:
        f.write(doc)
    return d + '/flagged.html'


def cmd_ref_flags(args):
    d = args.out_dir
    b = ref_load_build(d)
    mp, ans, jud = ref_load(d)
    miss_v, miss_j = sorted(set(mp) - set(ans)), sorted(set(mp) - set(jud))
    if miss_v or miss_j or set(ans) - set(mp) or set(jud) - set(mp):
        sys.exit(f'incomplete: refv missing {len(miss_v)} {miss_v[:5]}, refj missing {len(miss_j)} {miss_j[:5]}')
    assert sha256(b['val']) == b['val_sha256'], f'{b["val"]} changed since ref-build'
    src, qids = ref_source(b)
    assert sorted(m['qid'] for m in mp.values()) == qids
    allr = []
    for rid in sorted(mp):
        m, a, j = mp[rid], ans[rid], jud[rid]
        assert src[m['qid']]['question'] == m['question'] and src[m['qid']]['image_path'] == m['image_path']
        allr.append(dict(rid=rid, qid=m['qid'], wnid=m['wnid'], label=m['lemma'], gloss=m['gloss'], question=m['question'],
                         answer=a['answer'], referent_clear=a['referent_clear'], note=a['note'], verdict=j['verdict'],
                         reason=j['reason'], flags=flag_reasons(a, j), image_path=m['image_path'],
                         ref_image=f'{d}/img/{rid}.jpg', batch=m['batch'], evidence=m.get('evidence', '')))
    order, _ = tp.class_order()
    pos = {w: i for i, w in enumerate(order)}
    rank = {'different': 0, 'referent_unclear': 1, 'judge_unclear': 2}
    flagged = sorted((x for x in allr if x['flags']), key=lambda x: (rank[x['flags'][0]], pos[x['wnid']], x['qid']))
    for i, x in enumerate(flagged, 1):
        x['idx'] = i
    counts = dict(n=len(allr), flagged=len(flagged), verdicts=dict(collections.Counter(x['verdict'] for x in allr)),
                  referent_clear=dict(collections.Counter(x['referent_clear'] for x in allr)),
                  by_flag=dict(collections.Counter(f for x in flagged for f in x['flags'])),
                  flag_combos=dict(collections.Counter('+'.join(x['flags']) for x in flagged)),
                  image_unreadable=sum(1 for x in allr if x['answer'] == 'IMAGE_UNREADABLE'))
    write_jsonl(d + '/all_rows.jsonl', allr)
    write_jsonl(d + '/flagged.jsonl', flagged)
    summ = dict(created=now(), set=b['set'], val=b['val'], val_sha256=sha256(b['val']), n=len(allr),
                rule='judge verdict "different", or answerer referent_clear = no; judge verdict "unclear" is also listed',
                templates=dict(refv='refcheck-vision-v1', refj='refcheck-judge-v1'),
                counts=counts, flagged_file=d + '/flagged.jsonl', flagged_sha256=sha256(d + '/flagged.jsonl'),
                all_rows_file=d + '/all_rows.jsonl')
    summ['html'] = flagged_html(flagged, summ, d)
    summ['sheets'] = contact_sheets(flagged, d)
    dump_json(d + '/FLAGGED_SUMMARY.json', summ)
    print(json.dumps({k: v for k, v in summ.items() if k != 'sheets'} | dict(n_sheets=len(summ['sheets'])), ensure_ascii=False, indent=1))


# --------------------------------------------------------------------------- verify
def cmd_verify(args):
    """Checks of a final validation file: per-class counts, ReaL consistency, overlap with an optional training file
    and optional exclusion lists, duplicates (qid / path / content), all images from ImageNet val."""
    rows = read_jsonl(args.file)
    order, _ = tp.class_order()
    per = collections.Counter(r['wnid'] for r in rows)
    cats = collections.Counter(real_cat(r)[0] for r in rows)
    hv = {r['image_path']: sha256(r['image_path']) for r in rows}
    assert all(hv[r['image_path']] == r['img_sha256'] for r in rows), 'img_sha256 field mismatch'
    train = read_jsonl(args.train) if args.train else []
    th = {r.get('img_sha256') or sha256(r['image_path']) for r in train}
    ex_rows = [r for p in (args.exclude or []) for r in read_jsonl(p)]
    exh = {r['img_sha256'] for r in ex_rows if r.get('img_sha256')}
    c = dict(n=len(rows), n_ok=len(rows) == args.target * 1000,
             per_class_dist=dict(sorted(collections.Counter(per.get(w, 0) for w in order).items())),
             per_class_ok=all(per.get(w, 0) == args.target for w in order) and len(per) == 1000,
             real=dict(cats), real_ok=cats['ok'] == len(rows),
             train_qid_overlap=len({r['qid'] for r in rows} & {r['qid'] for r in train}),
             train_path_overlap=len({r['image_path'] for r in rows} & {r['image_path'] for r in train}),
             train_content_overlap=len(set(hv.values()) & th),
             exclude_path_hits=len({r['image_path'] for r in rows} & {r['image_path'] for r in ex_rows}),
             exclude_content_hits=len(set(hv.values()) & exh),
             dup_qid=len(rows) - len({r['qid'] for r in rows}), dup_path=len(rows) - len(set(hv)),
             dup_content=len(rows) - len(set(hv.values())),
             all_imagenet_val=all(r['image_path'].startswith(tp.IMG_VAL + '/') for r in rows),
             type=dict(collections.Counter(r['type'] for r in rows)))
    c['PASS'] = (c['n_ok'] and c['per_class_ok'] and c['real_ok'] and c['all_imagenet_val']
                 and not any(c[k] for k in ('train_qid_overlap', 'train_path_overlap', 'train_content_overlap',
                                            'exclude_path_hits', 'exclude_content_hits', 'dup_qid', 'dup_path', 'dup_content')))
    out = dict(created=now(), file=args.file, sha256=sha256(args.file), checks=c)
    if args.out:
        dump_json(args.out, out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    global REAL, REAL_SHA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    tp.add_config_args(ap)
    ap.add_argument('--real-json', default=None, help='ImageNet-ReaL labels (JSON list of 50000 lists of class indices)')
    ap.add_argument('--real-sha256', default=None, help='optional expected SHA-256 of the ReaL file')
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('check'); s.add_argument('file'); s.set_defaults(f=cmd_check)
    s = sp.add_parser('build-exclusion'); s.add_argument('--out', required=True); s.set_defaults(f=cmd_build_exclusion)
    s = sp.add_parser('filter'); s.add_argument('file'); s.add_argument('--out-kept', required=True)
    s.add_argument('--out-removed', required=True); s.set_defaults(f=cmd_filter)
    s = sp.add_parser('sample'); s.add_argument('--name', required=True, help='batch label; part of the RNG seed strings')
    s.add_argument('--out', default=None, help='output sample JSONL (default <name>.jsonl)')
    s.add_argument('--target', type=int, default=TARGET); s.add_argument('--per-class', type=int, default=None)
    s.add_argument('--current', action='append', help='JSONL of current valid validation questions (repeatable)')
    s.add_argument('--exclude', action='append', help='JSONL with image_path rows that must not be reused (repeatable)')
    s.set_defaults(f=cmd_sample)
    s = sp.add_parser('ref-build'); s.add_argument('--val', required=True, help='validation question JSONL (qid, wnid, type, ...)')
    s.add_argument('--out-dir', required=True); s.add_argument('--set', default='reason', help='label; part of the RNG seed string')
    s.add_argument('--types', nargs='+', default=['reasoning'], help='question types to check (default: reasoning)')
    s.add_argument('--batch-prefix', default='', help='only rows whose batch field starts with this prefix')
    s.add_argument('--shard-size', type=int, default=10); s.set_defaults(f=cmd_ref_build)
    s = sp.add_parser('ref-judge-build'); s.add_argument('--out-dir', required=True)
    s.add_argument('--shard-size', type=int, default=51); s.set_defaults(f=cmd_ref_judge_build)
    s = sp.add_parser('ref-dispatch'); s.add_argument('--out-dir', required=True)
    s.add_argument('--kind', choices=['refv', 'refj'], required=True); s.add_argument('--incomplete-only', action='store_true')
    s.set_defaults(f=cmd_ref_dispatch)
    s = sp.add_parser('ref-flags'); s.add_argument('--out-dir', required=True); s.set_defaults(f=cmd_ref_flags)
    s = sp.add_parser('verify'); s.add_argument('file'); s.add_argument('--out', default=None)
    s.add_argument('--target', type=int, default=TARGET); s.add_argument('--train', default=None, help='training question JSONL to check zero overlap')
    s.add_argument('--exclude', action='append', help='JSONL (image_path, img_sha256) rows that must not appear in the file')
    s.set_defaults(f=cmd_verify)
    a = ap.parse_args()
    tp.apply_config(a)
    if a.real_json:
        REAL = a.real_json
    if a.real_sha256:
        REAL_SHA = a.real_sha256
    a.f(a)


if __name__ == '__main__':
    main()
