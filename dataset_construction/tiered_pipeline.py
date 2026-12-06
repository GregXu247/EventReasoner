#!/usr/bin/env python3
"""N-ImageNet tiered question construction (one image per class per batch).

Each image gets a question of one of three tiers, tried in order: reasoning -> spatial -> recognition
(the image is never dropped); every question carries a type and an evidence sentence.
Question generation / fabrication check are done by a vision-capable LLM worker; the blind check
(question text only, no image) by a text LLM worker. This script does not call any model: it writes
shard input files (manifests) and reads shard output files that your LLM workers produce (see STAGES.md).

Subcommands (idempotent and resumable; state = OUT/state.json + shard files, the disk is the source of truth):
  init                                   sample one image per class (fixed seed) + hashes + zero-overlap check
  init-from-sample --sample FILE         initialise the same state from an existing sample JSONL instead of sampling
  build-gen    --round R --scope pilot|rest|retry [--shard-size 25]
  ingest-gen   --round R                 reconcile -> program-gate result -> assign opaque qid
  build-blind  --round R [--shard-size 40]
  ingest-blind --round R                 top-1 alias hit = leak -> re-generate one tier lower (at most 2 retries)
  dispatch     --kind gen|blind|fab --round R [--incomplete-only]
                                         print one worker instruction per shard as JSON (LLM hand-off point)
  status
  assemble                               final list + statistics
  build-fab    [--n-reasoning 60 --n-spatial 60 --n-recognition 20]
  ingest-fab
  build-review [--n 30]                  image + question + evidence review pages (plus fabrication-check page)
  verify                                 scripted checks -> VERIFY.json
  tables                                 print summary tables from STATS.json

Paths and exclusion lists are given as global options (before the subcommand) or environment variables:
  --out / TIERED_OUT                     output directory (default ./nimagenet_tiered_out)
  --imagenet-train / IMAGENET_TRAIN      ImageNet train root (<root>/<wnid>/*.JPEG)             [required for init]
  --nimagenet-train / NIMAGENET_TRAIN    N-ImageNet train event root (<root>/<wnid>/*.npz)      [required for init]
  --imagenet-val / IMAGENET_VAL, --nimagenet-val / NIMAGENET_VAL   same for the val split (optional)
  --class-index / TIERED_CLASS_INDEX     imagenet_class_index.json (default ../evaluation/imagenet_class_index.json)
  --scaffold / TIERED_SCAFFOLD           imagenet_query_scaffold.json (default data/imagenet_query_scaffold.json)
  --risky-classes / TIERED_RISKY         optional JSON {"wnids": [...]}: classes kept out of the pilot sample
  --val-sets / TIERED_VAL_SETS           optional JSONL files (rows with image_path) of existing validation images
                                         that must not overlap the sample (repeatable; env: os.pathsep-separated)
  --prior-train-sets / TIERED_PRIOR_TRAIN_SETS   optional JSONL files of already-used training images to exclude
  --qid-prefix / TIERED_QID_PREFIX, --file-prefix / TIERED_FILE_PREFIX   per-batch qid prefix and output file prefix
  --gen-model --gen-provider --blind-model --blind-provider   free-text labels recorded in the output records
"""
import argparse
import collections
import datetime
import hashlib
import html
import json
import os
import random
import re
import shutil
import statistics
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from gate import gate as gate_check  # noqa: E402  program gate
import t_io  # noqa: E402


# ----------------------------------------------------------------------------- alias matching
# Alias rule used to judge whether a free-text reply names the answer: strip the parenthesised / comma-separated
# Latin binomial, normalise (lower-case, drop non-alphanumerics), then match by exact equality or by a
# word-boundary substring in either direction (e.g. "dark-eyed junco" contains "junco").
def words(s):
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


def collapsed(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


def strip_latin(reply):
    r = re.sub(r'\([^)]*\)', ' ', reply)
    return r.split(',')[0]


def alias_hit(answer, reply):
    a1, r1 = words(answer), words(strip_latin(reply))
    a2, r2 = collapsed(answer), collapsed(strip_latin(reply))
    if not a1 or not r1:
        return False
    if a2 == r2:
        return True
    if re.search(r'(?<![a-z0-9])' + re.escape(a1) + r'(?![a-z0-9])', r1):
        return True
    if re.search(r'(?<![a-z0-9])' + re.escape(r1) + r'(?![a-z0-9])', a1):
        return True
    return False



def _root(v):
    return v.rstrip('/') if v else v


def _env_list(name):
    v = os.environ.get(name)
    return [x for x in v.split(os.pathsep) if x] if v else []


OUT = os.environ.get('TIERED_OUT', 'nimagenet_tiered_out')
SCAFFOLD = os.environ.get('TIERED_SCAFFOLD', os.path.join(SCRIPT_DIR, 'data', 'imagenet_query_scaffold.json'))
CLASS_INDEX = os.environ.get('TIERED_CLASS_INDEX',
                             os.path.join(SCRIPT_DIR, '..', 'evaluation', 'imagenet_class_index.json'))
IMG_TRAIN = _root(os.environ.get('IMAGENET_TRAIN'))
EV_TRAIN = _root(os.environ.get('NIMAGENET_TRAIN'))
IMG_VAL = _root(os.environ.get('IMAGENET_VAL'))
EV_VAL = _root(os.environ.get('NIMAGENET_VAL'))
# Per-batch qid prefix and output file prefix; defaults reproduce the first batch.
QID_PREFIX = os.environ.get('TIERED_QID_PREFIX', 'TQ')
FILE_PREFIX = os.environ.get('TIERED_FILE_PREFIX', 'tiered_1k')
RISKY = os.environ.get('TIERED_RISKY') or None            # optional JSON {"wnids": [...]}
VAL_SETS = _env_list('TIERED_VAL_SETS')                    # optional JSONL lists of existing validation images
PRIOR_TRAIN_SETS = _env_list('TIERED_PRIOR_TRAIN_SETS')    # optional JSONL lists of already-used training images
GEN_TEMPLATE = os.path.join(SCRIPT_DIR, 'gen_tiered_prompt_template.md')
FAB_TEMPLATE = os.path.join(SCRIPT_DIR, 'fabcheck_prompt_template.md')
GEN_DISPATCH = os.path.join(SCRIPT_DIR, 'prompts', 'GEN_DISPATCH.md')
BLIND_DISPATCH = os.path.join(SCRIPT_DIR, 'prompts', 'BLIND_DISPATCH.md')
FAB_DISPATCH = os.path.join(SCRIPT_DIR, 'prompts', 'FAB_DISPATCH.md')
HELPER = os.path.join(SCRIPT_DIR, 't_io.py')
# Free-text labels of the LLM workers, recorded in state and output records (set with --gen-model etc.).
GEN_ROUTE = dict(provider=os.environ.get('TIERED_GEN_PROVIDER', 'unspecified'),
                 model=os.environ.get('TIERED_GEN_MODEL', 'unspecified'))
BLIND_ROUTE = dict(provider=os.environ.get('TIERED_BLIND_PROVIDER', 'unspecified'),
                   model=os.environ.get('TIERED_BLIND_MODEL', 'unspecified'))
GEN_PV, BLIND_PV, FAB_PV = 'tiered-gen-v1.1', 'blind-v1', 'tiered-fab-v1.1'
SEED = 20261021
PILOT_N = 50
RISKY_SHARD = 3
MAX_COUNTED = 3          # first attempt + at most 2 retries
MAX_NO_OUTPUT = 2        # re-dispatch limit for the same image/tier when the worker produced nothing; not counted as a retry
TIERS = ['reasoning', 'spatial', 'recognition']
ANIMAL_IDX = 398         # imagenet_class_index 0..397 are animal classes

_CONFIG_PATHS = [('--out', 'OUT'), ('--imagenet-train', 'IMG_TRAIN'), ('--nimagenet-train', 'EV_TRAIN'),
                 ('--imagenet-val', 'IMG_VAL'), ('--nimagenet-val', 'EV_VAL'), ('--class-index', 'CLASS_INDEX'),
                 ('--scaffold', 'SCAFFOLD'), ('--risky-classes', 'RISKY'), ('--qid-prefix', 'QID_PREFIX'),
                 ('--file-prefix', 'FILE_PREFIX')]
_CONFIG_LISTS = [('--val-sets', 'VAL_SETS'), ('--prior-train-sets', 'PRIOR_TRAIN_SETS')]
_CONFIG_ROUTES = [('--gen-model', GEN_ROUTE, 'model'), ('--gen-provider', GEN_ROUTE, 'provider'),
                  ('--blind-model', BLIND_ROUTE, 'model'), ('--blind-provider', BLIND_ROUTE, 'provider')]


def add_config_args(ap):
    """Add the global path / exclusion-list options (see module docstring) to a top-level parser."""
    for flag, var in _CONFIG_PATHS:
        ap.add_argument(flag, dest='cfg_' + var, default=None, metavar='VALUE')
    for flag, var in _CONFIG_LISTS:
        ap.add_argument(flag, dest='cfg_' + var, action='append', default=None, metavar='JSONL')
    for flag, route, key in _CONFIG_ROUTES:
        ap.add_argument(flag, dest=f'cfg_{id(route)}_{key}', default=None, metavar='LABEL')


def apply_config(a):
    """Copy parsed global options into the module-level configuration."""
    g = globals()
    for _, var in _CONFIG_PATHS + _CONFIG_LISTS:
        v = getattr(a, 'cfg_' + var, None)
        if v is not None:
            g[var] = v
    for var in ('IMG_TRAIN', 'EV_TRAIN', 'IMG_VAL', 'EV_VAL'):
        g[var] = _root(g[var])
    for _, route, key in _CONFIG_ROUTES:
        v = getattr(a, f'cfg_{id(route)}_{key}', None)
        if v is not None:
            route[key] = v


def require(**need):
    """Exit with a clear message if a required path option is not set. Usage: require(IMG_TRAIN='--imagenet-train')."""
    miss = [f'{flag} (or the matching environment variable)' for var, flag in need.items() if not globals().get(var)]
    if miss:
        raise SystemExit('missing required option(s): ' + ', '.join(miss))


# ----------------------------------------------------------------------------- io
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def dump_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def P(*parts):
    return os.path.join(OUT, *parts)


def now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def load_state():
    return json.load(open(P('state.json'), encoding='utf-8'))


def save_state(st):
    st['meta']['updated'] = now()
    dump_json(P('state.json'), st)


def load_scaffold():
    return {r['wnid']: r for r in json.load(open(SCAFFOLD, encoding='utf-8'))}


def class_order():
    ci = json.load(open(CLASS_INDEX, encoding='utf-8'))
    return [ci[str(i)][0] for i in range(1000)], {ci[str(i)][0]: ci[str(i)][1] for i in range(1000)}


def npz_for(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    wnid = os.path.basename(os.path.dirname(image_path))
    if IMG_VAL and image_path.startswith(IMG_VAL + '/'):
        return f'{EV_VAL}/{wnid}/{stem}.npz'
    assert IMG_TRAIN and image_path.startswith(IMG_TRAIN + '/'), image_path
    return f'{EV_TRAIN}/{wnid}/{stem}.npz'


def code_blocks(md_path):
    md = open(md_path, encoding='utf-8').read()
    return re.findall(r'```\n(.*?)\n```', md, re.S)


def gen_template():
    blocks = code_blocks(GEN_TEMPLATE)
    return blocks[0], blocks[1]          # main template, tier_note (rewrite)


def render_gen(sc, tier_note=''):
    tpl, _ = gen_template()
    sib = ', '.join(sc['siblings']) if sc['siblings'] else '(none)'
    out = (tpl.replace('{lemma}', sc['lemma']).replace('{gloss}', sc['gloss'])
              .replace('{banned_terms}', ', '.join(sc['banned_terms'])).replace('{siblings}', sib)
              .replace('{tier_note}', tier_note))
    assert not re.search(r'\{(lemma|gloss|banned_terms|siblings|tier_note)\}', out)
    return out


def render_tier_note(prev_q, prev_guess, start):
    _, note = gen_template()
    label = {'spatial': '2 (spatial)', 'recognition': '3 (recognition)'}[start]
    return '\n' + (note.replace('{prev_question}', prev_q).replace('{prev_guess}', prev_guess)
                   .replace('{start}', label))


def norm_q(q):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', q.lower()).split())


def lower_tier(t):
    return TIERS[min(TIERS.index(t) + 1, 2)]


# ----------------------------------------------------------------------------- init (sampling)
def image_set(paths):
    s = set()
    for p in paths:
        for r in read_jsonl(p):
            if r.get('image_path'):
                s.add(r['image_path'])
    return s


def cmd_init(args):
    require(IMG_TRAIN='--imagenet-train', EV_TRAIN='--nimagenet-train')
    os.makedirs(OUT, exist_ok=True)
    for d in ('shards/gen', 'shards/blind', 'shards/fab', 'rounds'):
        os.makedirs(P(d), exist_ok=True)
    if os.path.exists(P('state.json')) and not args.force:
        raise SystemExit('state.json exists')
    scaff = load_scaffold()
    order, names = class_order()
    with open(P('classlist1000.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(names[w] for w in order) + '\n')
    prior_train = image_set([p for p in PRIOR_TRAIN_SETS if os.path.exists(p)])
    items, problems = {}, []
    for w in order:
        files = sorted(f for f in os.listdir(f'{IMG_TRAIN}/{w}') if f.endswith('.JPEG'))
        cands = [f'{IMG_TRAIN}/{w}/{f}' for f in files]
        cands = [p for p in cands if p not in prior_train and os.path.isfile(npz_for(p))]
        if not cands:
            problems.append(f'{w}: no candidate')
            continue
        rng = random.Random(f'{SEED}:{w}')
        img = rng.choice(cands)
        iid = f'I-{w}'
        items[iid] = dict(wnid=w, lemma=scaff[w]['lemma'], class_idx=order.index(w), image_path=img,
                          event_npz_path=npz_for(img), img_sha256=sha256(img), n_candidates=len(cands),
                          status='pending', next_start='reasoning', tier_note='', attempts=[],
                          counted=0, no_output=0, final=None, fail_reason=None)
    # zero-overlap check against existing validation images (path / file-name stem / content hash)
    val_paths = image_set([p for p in VAL_SETS if os.path.exists(p)])
    val_stems = {os.path.splitext(os.path.basename(p))[0] for p in val_paths}
    val_hashes = {sha256(p) for p in sorted(val_paths) if os.path.isfile(p)}
    ov = dict(path=sum(it['image_path'] in val_paths for it in items.values()),
              stem=sum(os.path.splitext(os.path.basename(it['image_path']))[0] in val_stems for it in items.values()),
              content_hash=sum(it['img_sha256'] in val_hashes for it in items.values()))
    dup_img = len(items) - len({it['img_sha256'] for it in items.values()})
    rng = random.Random(f'{SEED}:pilot')
    risky = set(json.load(open(RISKY))['wnids']) if RISKY else set()
    pilot = sorted(rng.sample([w for w in order if w not in risky], PILOT_N), key=order.index)
    sample_rows = [dict(item_id=k, wnid=v['wnid'], lemma=v['lemma'], image_path=v['image_path'],
                        event_npz_path=v['event_npz_path'], img_sha256=v['img_sha256'])
                   for k, v in sorted(items.items(), key=lambda kv: kv[1]['class_idx'])]
    write_jsonl(P('sample_1000.jsonl'), sample_rows)
    st = dict(meta=dict(created=now(), seed=SEED, out=OUT, gen_route=GEN_ROUTE, blind_route=BLIND_ROUTE,
                        gen_prompt_version=GEN_PV, blind_prompt_version=BLIND_PV, fab_prompt_version=FAB_PV,
                        gen_template_sha256=sha256(GEN_TEMPLATE), fab_template_sha256=sha256(FAB_TEMPLATE)),
              pilot_wnids=pilot, risky_wnids=sorted(risky), items=items, attempts={}, qids={},
              counters=dict(attempt=0), rounds={}, fab={}, review=[])
    save_state(st)
    hashes = dict(
        rule=(f'one image per class: JPEGs under <imagenet-train>/<wnid>/ sorted by file name, excluding images in the prior '
              f'training lists ({len(prior_train)} images) and images without an event npz; random.Random("{SEED}:<wnid>").choice'),
        seed=SEED, n_items=len(items), problems=problems,
        sample_1000_jsonl_sha256=sha256(P('sample_1000.jsonl')),
        val_overlap=ov, val_reference_images=len(val_paths), val_reference_sets={p: (sha256(p) if os.path.exists(p) else None) for p in VAL_SETS},
        prior_train_sets={p: (sha256(p) if os.path.exists(p) else None) for p in PRIOR_TRAIN_SETS},
        duplicate_images_in_sample=dup_img, pilot_wnids=pilot,
        inputs={p: sha256(p) for p in (SCAFFOLD, CLASS_INDEX, RISKY, GEN_TEMPLATE, FAB_TEMPLATE, GEN_DISPATCH,
                                       BLIND_DISPATCH, FAB_DISPATCH, os.path.join(SCRIPT_DIR, 'gate.py'),
                                       HELPER, os.path.abspath(__file__)) if p},
        classlist1000_sha256=sha256(P('classlist1000.txt')))
    dump_json(P('SAMPLE_HASHES.json'), hashes)
    print(json.dumps(dict(n=len(items), problems=problems, val_overlap=ov, dup=dup_img,
                          val_ref=len(val_paths), prior_train=len(prior_train)), ensure_ascii=False))
    if problems or any(ov.values()) or dup_img:
        sys.exit(1)


def cmd_init_from_sample(args):
    """Initialise a batch state from an existing sample file (JSONL rows: item_id, wnid, lemma, class_idx,
    image_path, event_npz_path, img_sha256) instead of sampling inside `init`. Same state layout as `init`."""
    os.makedirs(OUT, exist_ok=True)
    for d in ('shards/gen', 'shards/blind', 'shards/fab', 'rounds'):
        os.makedirs(P(d), exist_ok=True)
    if os.path.exists(P('state.json')):
        raise SystemExit('state.json exists')
    order, names = class_order()
    with open(P('classlist1000.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(names[w] for w in order) + '\n')
    items = {}
    for r in read_jsonl(args.sample):
        assert sha256(r['image_path']) == r['img_sha256'] and os.path.isfile(r['event_npz_path']), r
        items[r['item_id']] = dict(wnid=r['wnid'], lemma=r['lemma'], class_idx=r['class_idx'], image_path=r['image_path'],
                                   event_npz_path=r['event_npz_path'], img_sha256=r['img_sha256'], n_candidates=None,
                                   status='pending', next_start='reasoning', tier_note='', attempts=[], counted=0,
                                   no_output=0, final=None, fail_reason=None)
    risky = sorted(json.load(open(RISKY))['wnids']) if RISKY else []
    st = dict(meta=dict(created=now(), seed=SEED, out=OUT, qid_prefix=QID_PREFIX, sample_file=args.sample,
                        sample_sha256=sha256(args.sample), gen_route=GEN_ROUTE, blind_route=BLIND_ROUTE,
                        gen_prompt_version=GEN_PV, blind_prompt_version=BLIND_PV, fab_prompt_version=FAB_PV,
                        gen_template_sha256=sha256(GEN_TEMPLATE), t_io_sha256=sha256(HELPER)),
              pilot_wnids=[], risky_wnids=risky, items=items, attempts={}, qids={}, counters=dict(attempt=0),
              rounds={}, fab={}, review=[])
    save_state(st)
    print('items', len(items))


# ----------------------------------------------------------------------------- gen
def new_attempt(st, iid, R, shard):
    it = st['items'][iid]
    st['counters']['attempt'] += 1
    aid = f'A{st["counters"]["attempt"]:05d}'
    start = it['next_start']
    allowed = TIERS[TIERS.index(start):]
    st['attempts'][aid] = dict(item=iid, round=R, shard=shard, start=start, allowed=allowed,
                               tier_note=it['tier_note'], status='gen_inflight', gen=None, qid=None,
                               blind=None, outcome=None)
    it['attempts'].append(aid)
    it['status'] = 'gen_inflight'
    return aid


def cmd_build_gen(args):
    st = load_state()
    R = str(args.round)
    rd = st['rounds'].setdefault(R, dict(gen_shards=[], blind_shards=[], log=[]))
    scaff = load_scaffold()
    if args.scope == 'pilot':
        todo = [f'I-{w}' for w in st['pilot_wnids'] if st['items'][f'I-{w}']['status'] == 'pending']
    elif args.scope == 'rest':
        todo = [k for k, v in sorted(st['items'].items(), key=lambda kv: kv[1]['class_idx'])
                if v['status'] == 'pending' and not v['attempts']]
    else:  # retry: has attempts and went back to pending (leak -> lower tier / no output / unreadable image)
        todo = [k for k, v in sorted(st['items'].items(), key=lambda kv: kv[1]['class_idx'])
                if v['status'] == 'pending' and v['attempts']]
    risky = set(st['risky_wnids'])
    normal = [i for i in todo if st['items'][i]['wnid'] not in risky]
    rk = [i for i in todo if st['items'][i]['wnid'] in risky]
    rng = random.Random(f'{SEED}:shuffle:{R}:{args.scope}')
    rng.shuffle(normal)       # shuffle classes so a shard does not concentrate adjacent classes
    groups = [normal[i:i + args.shard_size] for i in range(0, len(normal), args.shard_size)]
    groups += [rk[i:i + RISKY_SHARD] for i in range(0, len(rk), RISKY_SHARD)]
    made = []
    for g in groups:
        sid = f'r{int(R):02d}_g{len(rd["gen_shards"]):03d}'
        rows = []
        for iid in g:
            aid = new_attempt(st, iid, R, sid)
            it = st['items'][iid]
            a = st['attempts'][aid]
            rows.append(dict(item_id=aid, wnid=it['wnid'], image_path=it['image_path'],
                             allowed_types=a['allowed'], prompt=render_gen(scaff[it['wnid']], it['tier_note'])))
        write_jsonl(P('shards/gen', f'{sid}.manifest.jsonl'), rows)
        rd['gen_shards'].append(dict(id=sid, n=len(rows), scope=args.scope, built=now()))
        made.append((sid, len(rows)))
    save_state(st)
    print(f'round {R} scope {args.scope}: {len(todo)} items -> {len(made)} shards', made)


def cmd_ingest_gen(args):
    st = load_state()
    R = str(args.round)
    rd = st['rounds'][R]
    rng = random.Random(f'{SEED}:qid:{R}:{len(st["qids"])}')
    used_q = set(st['qids'])
    stats = collections.Counter()
    for sh in rd['gen_shards']:
        out = {r['item_id']: r for r in read_jsonl(P('shards/gen', f'{sh["id"]}.out.jsonl'))}
        for m in read_jsonl(P('shards/gen', f'{sh["id"]}.manifest.jsonl')):
            aid = m['item_id']
            a = st['attempts'][aid]
            if a['status'] != 'gen_inflight':
                continue
            it = st['items'][a['item']]
            if aid not in out:
                if not args.final:
                    stats['still_missing'] += 1
                    continue
                a['status'], a['outcome'] = 'done', 'no_output'
                it['no_output'] += 1
                stats['no_output'] += 1
                if it['no_output'] > MAX_NO_OUTPUT:
                    it['status'], it['fail_reason'] = 'failed', 'no_output_repeated'
                else:
                    it['status'] = 'pending'          # re-dispatch same image/tier; not counted as a retry
                continue
            g = out[aid]
            a['gen'] = {k: g[k] for k in ('type', 'question', 'evidence', 'why_not_higher', 'image_issue',
                                          'gate_problems', '_ts')}
            if g['image_issue'] == 'image_unreadable':
                a['status'], a['outcome'] = 'done', 'unreadable'
                it['no_output'] += 1
                stats['unreadable'] += 1
                if it['no_output'] > 1:
                    it['status'], it['fail_reason'] = 'failed', 'image_unreadable'
                else:
                    it['status'] = 'pending'
                continue
            if g['gate_problems']:
                a['status'], a['outcome'] = 'done', 'gate_fail'
                stats['gate_fail'] += 1
                settle_counted(st, a['item'], aid, 'gate_fail', None)
                continue
            while True:
                q = f'{QID_PREFIX}{rng.randrange(10**5):05d}'
                if q not in used_q:
                    break
            used_q.add(q)
            a['qid'], a['status'] = q, 'blind_pending'
            st['qids'][q] = aid
            it['status'] = 'blind_pending'
            stats['to_blind'] += 1
    rd['log'].append(dict(ts=now(), op='ingest-gen', final=bool(args.final), stats=dict(stats)))
    save_state(st)
    print(f'ingest-gen round {R}:', dict(stats))


def settle_counted(st, iid, aid, outcome, guess):
    """Counted failure (leak / gate failure): re-generate one tier lower, or mark the item failed."""
    it = st['items'][iid]
    a = st['attempts'][aid]
    it['counted'] += 1
    if it['counted'] >= MAX_COUNTED:
        it['status'], it['fail_reason'] = 'failed', f'{outcome}_after_{MAX_COUNTED}_attempts'
        return
    used_type = (a['gen'] or {}).get('type') or a['start']
    start = lower_tier(used_type)
    it['next_start'] = start
    prev_q = (a['gen'] or {}).get('question', '')
    if outcome == 'leak':
        it['tier_note'] = render_tier_note(prev_q, guess, start)
    else:   # gate_fail: the previous question violated the program gate; same downgrade rule (rewrite template, reason in place of the guess)
        it['tier_note'] = render_tier_note(prev_q, '(rejected: rule violation, not a guess)', start)
    it['status'] = 'pending'


# ----------------------------------------------------------------------------- blind
def cmd_build_blind(args):
    st = load_state()
    R = str(args.round)
    rd = st['rounds'][R]
    pend = [aid for aid, a in st['attempts'].items() if a['status'] == 'blind_pending']
    rng = random.Random(f'{SEED}:blind:{R}:{len(rd["blind_shards"])}')
    rng.shuffle(pend)
    made = []
    for i in range(0, len(pend), args.shard_size):
        g = pend[i:i + args.shard_size]
        sid = f'r{int(R):02d}_b{len(rd["blind_shards"]):03d}'
        rows = [dict(qid=st['attempts'][a]['qid'], question=st['attempts'][a]['gen']['question']) for a in g]
        write_jsonl(P('shards/blind', f'{sid}.in.jsonl'), rows)
        for a in g:
            st['attempts'][a]['status'] = 'blind_inflight'
            st['attempts'][a]['blind_shard'] = sid
            st['items'][st['attempts'][a]['item']]['status'] = 'blind_inflight'
        rd['blind_shards'].append(dict(id=sid, n=len(rows), built=now()))
        made.append((sid, len(rows)))
    save_state(st)
    print(f'blind round {R}: {len(pend)} questions -> {made}')


def cmd_ingest_blind(args):
    st = load_state()
    R = str(args.round)
    rd = st['rounds'][R]
    stats = collections.Counter()
    for sh in rd['blind_shards']:
        outs = {r['qid']: r for r in read_jsonl(P('shards/blind', f'{sh["id"]}.out.jsonl'))}
        for r in read_jsonl(P('shards/blind', f'{sh["id"]}.in.jsonl')):
            aid = st['qids'][r['qid']]
            a = st['attempts'][aid]
            if a['status'] != 'blind_inflight':
                continue
            if r['qid'] not in outs:
                stats['missing'] += 1
                if args.final:      # missing row -> back to the blind queue
                    a['status'] = 'blind_pending'
                    st['items'][a['item']]['status'] = 'blind_pending'
                continue
            o = outs[r['qid']]
            lemma = st['items'][a['item']]['lemma']
            hit = alias_hit(lemma, o['top3'][0])
            a['blind'] = dict(top3=o['top3'], verdict=o['verdict'], top1_hit=hit,
                              top3_hit=any(alias_hit(lemma, t) for t in o['top3']), shard=sh['id'], _ts=o['_ts'])
            a['status'] = 'done'
            it = st['items'][a['item']]
            if hit:
                a['outcome'] = 'leak'
                stats['leak'] += 1
                settle_counted(st, a['item'], aid, 'leak', o['top3'][0])
            else:
                a['outcome'] = 'accepted'
                it['status'], it['final'] = 'accepted', aid
                stats['accepted'] += 1
    rd['log'].append(dict(ts=now(), op='ingest-blind', final=bool(args.final), stats=dict(stats)))
    save_state(st)
    print(f'ingest-blind round {R}:', dict(stats))


# ----------------------------------------------------------------------------- dispatch
def fnv1a(s):
    h = 0x811c9dc5
    for b in s.encode('utf-8'):
        h = ((h ^ b) * 0x01000193) & 0xffffffff
    return f'{h:08x}'


def dispatch_body(path):
    md = open(path, encoding='utf-8').read()
    return md, fnv1a(md)


def cmd_dispatch(args):
    """Call your LLM client here: read the printed jobs (one worker instruction per shard).

    Each job's `prompt` is the full worker instruction (prompts/*_DISPATCH.md with placeholders filled). A worker
    runs it with tool access: it reads image files (gen/fab), runs t_io.py to record results, and thereby writes
    <shard>.out.jsonl next to the shard input. Alternatively implement the worker yourself: read the shard input
    (manifest / .in.jsonl), call your model, and append rows in the documented format (STAGES.md) to the .out.jsonl file.
    """
    st = load_state()
    jobs = []
    if args.kind in ('gen', 'blind'):
        rd = st['rounds'][str(args.round)]
        shards = rd['gen_shards'] if args.kind == 'gen' else rd['blind_shards']
    else:
        shards = st['fab'].get('shards', [])
    tpl, fp = dispatch_body({'gen': GEN_DISPATCH, 'blind': BLIND_DISPATCH, 'fab': FAB_DISPATCH}[args.kind])
    for sh in shards:
        if args.kind == 'blind':
            inp, out = P('shards/blind', f'{sh["id"]}.in.jsonl'), P('shards/blind', f'{sh["id"]}.out.jsonl')
            n_in, n_done = len(read_jsonl(inp)), len(read_jsonl(out))
            body = (tpl.replace('{IN}', inp).replace('{OUT}', out).replace('{CLASSLIST}', P('classlist1000.txt'))
                       .replace('{HELPER}', HELPER).replace('{N}', str(n_in)))
        else:
            sub = 'gen' if args.kind == 'gen' else 'fab'
            man, out = P(f'shards/{sub}', f'{sh["id"]}.manifest.jsonl'), P(f'shards/{sub}', f'{sh["id"]}.out.jsonl')
            n_in, n_done = len(read_jsonl(man)), len(read_jsonl(out))
            body = (tpl.replace('{MANIFEST}', man).replace('{OUT}', out).replace('{HELPER}', HELPER)
                       .replace('{N}', str(n_in)))
        if args.incomplete_only and n_done >= n_in:
            continue
        if args.scope and sh.get('scope') and sh['scope'] != args.scope:
            continue
        jobs.append(dict(id=sh['id'], n=n_in, done=n_done, prompt=body))
    route = GEN_ROUTE if args.kind in ('gen', 'fab') else BLIND_ROUTE
    print(json.dumps(dict(kind=args.kind, route=route, dispatch_fnv=fp, shards=jobs), ensure_ascii=False))


def cmd_status(args):
    st = load_state()
    c = collections.Counter(v['status'] for v in st['items'].values())
    a = collections.Counter(v['status'] for v in st['attempts'].values())
    o = collections.Counter(v['outcome'] for v in st['attempts'].values())
    print('items', dict(c), '| attempts', dict(a), '| outcomes', dict(o))
    for R, rd in sorted(st['rounds'].items(), key=lambda kv: int(kv[0])):
        g = [(s['id'], len(read_jsonl(P('shards/gen', f'{s["id"]}.out.jsonl'))), s['n']) for s in rd['gen_shards']]
        b = [(s['id'], len(read_jsonl(P('shards/blind', f'{s["id"]}.out.jsonl'))), s['n']) for s in rd['blind_shards']]
        print(f'round {R}: gen done {sum(x[1] for x in g)}/{sum(x[2] for x in g)} '
              f'({sum(x[1] >= x[2] for x in g)}/{len(g)} shards); blind done {sum(x[1] for x in b)}/{sum(x[2] for x in b)}')


# ----------------------------------------------------------------------------- assemble / stats
def qstats(qs):
    if not qs:
        return dict(n=0)
    w = sorted(len(q.split()) for q in qs)
    q1, med, q3 = statistics.quantiles(w, n=4) if len(w) > 1 else (w[0], w[0], w[0])
    return dict(n=len(w), median=med, q1=q1, q3=q3, mean=round(statistics.mean(w), 2), min=w[0], max=w[-1],
                hist={f'{lo}-{lo + 4}': sum(lo <= x <= lo + 4 for x in w) for lo in (1, 6, 11, 16, 21)})


def pct(a, b):
    return None if not b else round(100.0 * a / b, 1)


def opener(q):
    return ' '.join(re.findall(r"[a-z']+", q.lower())[:2])


def final_record(st, iid):
    it = st['items'][iid]
    a = st['attempts'][it['final']]
    g = a['gen']
    return dict(wnid=it['wnid'], answer=it['lemma'], image_path=it['image_path'],
                event_npz_path=it['event_npz_path'], question=g['question'], type=g['type'],
                evidence=g['evidence'], why_not_higher=g['why_not_higher'], image_issue=g['image_issue'],
                qid=a['qid'], gate='pass', blind_guard='pass', gen_model=GEN_ROUTE['model'], date=now()[:10],
                split='val' if (IMG_VAL and it['image_path'].startswith(IMG_VAL + '/')) else 'train', attempt=it['final'], n_attempts=len(it['attempts']), n_counted=it['counted'],
                blind=dict(top3=a['blind']['top3'], verdict=a['blind']['verdict'], top3_hit=a['blind']['top3_hit']),
                provenance=dict(gen=dict(route=GEN_ROUTE, prompt_version=GEN_PV, round=int(a['round']),
                                         shard=a['shard'], start_tier=a['start']),
                                blind=dict(route=BLIND_ROUTE, prompt_version=BLIND_PV, shard=a['blind']['shard'],
                                           rule='top1_alias_hit_returns_regardless_of_verdict'),
                                sample=dict(seed=SEED, img_sha256=it['img_sha256'])))


def attempt_rows(st):
    rows = []
    for aid, a in sorted(st['attempts'].items()):
        it = st['items'][a['item']]
        g = a['gen'] or {}
        rows.append(dict(attempt=aid, item=a['item'], wnid=it['wnid'], answer=it['lemma'], round=int(a['round']),
                         shard=a['shard'], start=a['start'], type=g.get('type'), question=g.get('question'),
                         evidence=g.get('evidence'), why_not_higher=g.get('why_not_higher'),
                         image_issue=g.get('image_issue'), gate_problems=g.get('gate_problems'),
                         qid=a['qid'], blind=a['blind'], outcome=a['outcome'], gen_ts=g.get('_ts')))
    return rows


def compute_stats(st):
    items = st['items']
    att = st['attempts']
    S = {}
    acc = [k for k, v in items.items() if v['status'] == 'accepted']
    fail = [k for k, v in items.items() if v['status'] == 'failed']
    S['items'] = dict(total=len(items), accepted=len(acc), failed=len(fail),
                      other=len(items) - len(acc) - len(fail),
                      fail_reasons=dict(collections.Counter(items[k]['fail_reason'] for k in fail)))
    # tier distribution of first attempts (the first attempt per image that produced a question)
    first = []
    for k, v in items.items():
        for aid in v['attempts']:
            g = att[aid]['gen']
            if g and g.get('type'):
                first.append(att[aid])
                break
    S['first_type'] = {t: dict(n=sum(a['gen']['type'] == t for a in first),
                               pct=pct(sum(a['gen']['type'] == t for a in first), len(first))) for t in TIERS}
    S['first_type']['n_items'] = len(first)
    fin = [att[items[k]['final']] for k in acc]
    S['final_type'] = {t: dict(n=sum(a['gen']['type'] == t for a in fin),
                               pct_of_accepted=pct(sum(a['gen']['type'] == t for a in fin), len(fin)),
                               pct_of_1000=pct(sum(a['gen']['type'] == t for a in fin), len(items)))
                       for t in TIERS}
    # animal / non-animal
    grp = {}
    for name, cond in (('animal', lambda v: v['class_idx'] < ANIMAL_IDX), ('non_animal', lambda v: v['class_idx'] >= ANIMAL_IDX)):
        f2 = [att[v['final']] for v in items.values() if v['status'] == 'accepted' and cond(v)]
        grp[name] = {t: pct(sum(a['gen']['type'] == t for a in f2), len(f2)) for t in TIERS}
        grp[name]['n'] = len(f2)
    S['final_type_by_group'] = grp
    # blind-check leak rate (by the tier used in the attempt; by round)
    judged = [a for a in att.values() if a['blind']]
    S['blind'] = {}
    by_round = collections.defaultdict(list)
    for a in judged:
        by_round[a['round']].append(a)
    def leak_table(rows):
        out = {}
        for t in TIERS:
            r2 = [a for a in rows if a['gen']['type'] == t]
            out[t] = dict(n=len(r2), leak=sum(a['blind']['top1_hit'] for a in r2),
                          leak_pct=pct(sum(a['blind']['top1_hit'] for a in r2), len(r2)),
                          top3_pct=pct(sum(a['blind']['top3_hit'] for a in r2), len(r2)),
                          verdicts=dict(collections.Counter(a['blind']['verdict'] for a in r2)))
        out['all'] = dict(n=len(rows), leak=sum(a['blind']['top1_hit'] for a in rows),
                          leak_pct=pct(sum(a['blind']['top1_hit'] for a in rows), len(rows)),
                          top3_pct=pct(sum(a['blind']['top3_hit'] for a in rows), len(rows)))
        return out
    S['blind']['all_judged'] = leak_table(judged)
    for R, rows in sorted(by_round.items(), key=lambda kv: int(kv[0])):
        S['blind'][f'round_{R}'] = leak_table(rows)
    # first blind-checked question per image (= first-round leak rate, by tier)
    first_judged = []
    for v in items.values():
        for aid in v['attempts']:
            if att[aid]['blind']:
                first_judged.append(att[aid])
                break
    S['blind']['first_judged_per_image'] = leak_table(first_judged)
    # retries and failures
    S['retries'] = dict(
        counted_hist=dict(collections.Counter(v['counted'] for v in items.values())),
        attempts_hist=dict(collections.Counter(len(v['attempts']) for v in items.values())),
        outcomes=dict(collections.Counter(a['outcome'] for a in att.values())),
        accepted_after_retry=sum(1 for v in items.values() if v['status'] == 'accepted' and v['counted'] > 0),
        downgrade_paths=dict(collections.Counter(
            ' > '.join((att[a]['gen'] or {}).get('type') or att[a]['outcome'] for a in v['attempts'])
            for v in items.values() if len(v['attempts']) > 1)))
    # program-gate rejects
    rej = []
    for R, rd in st['rounds'].items():
        for sh in rd['gen_shards']:
            rej += read_jsonl(P('shards/gen', f'{sh["id"]}.out.jsonl.rejects.jsonl'))
    S['gate_rejects'] = dict(n=len(rej), items=len({r['item_id'] for r in rej}),
                             by_kind=dict(collections.Counter(k for r in rej for k, _ in r['problems'])))
    S['image_issue'] = dict(collections.Counter((att[v['attempts'][-1]]['gen'] or {}).get('image_issue')
                                                for v in items.values() if v['attempts']))
    # question length
    S['length_final'] = {t: qstats([a['gen']['question'] for a in fin if a['gen']['type'] == t]) for t in TIERS}
    S['length_final']['all'] = qstats([a['gen']['question'] for a in fin])
    qs = [a['gen']['question'] for a in fin]
    S['style'] = dict(
        openers_top=collections.Counter(opener(q) for q in qs).most_common(10),
        distinct_openers=len({opener(q) for q in qs}),
        center_middle_pct=pct(sum(bool(re.search(r'\b(center|centre|middle)\b', q.lower())) for q in qs), len(qs)),
        duplicate_questions=len(qs) - len({norm_q(q) for q in qs}))
    # timing
    tl = {}
    for R, rd in st['rounds'].items():
        g_ts = [r['_ts'] for sh in rd['gen_shards'] for r in read_jsonl(P('shards/gen', f'{sh["id"]}.out.jsonl'))]
        b_ts = [r['_ts'] for sh in rd['blind_shards'] for r in read_jsonl(P('shards/blind', f'{sh["id"]}.out.jsonl'))]
        tl[R] = dict(gen_built=min((s['built'] for s in rd['gen_shards']), default=None),
                     gen_first=min(g_ts, default=None), gen_last=max(g_ts, default=None), gen_n=len(g_ts),
                     blind_built=min((s['built'] for s in rd['blind_shards']), default=None),
                     blind_last=max(b_ts, default=None), blind_n=len(b_ts))
    S['timeline'] = tl
    # fabrication-check sample
    if st['fab'].get('results'):
        fr = st['fab']['results']
        S['fabcheck'] = {}
        for t in TIERS + ['all']:
            rows = [r for r in fr.values() if t == 'all' or r['type'] == t]
            S['fabcheck'][t] = dict(n=len(rows), fail=sum(r['verdict'] == 'fail' for r in rows),
                                    fail_pct=pct(sum(r['verdict'] == 'fail' for r in rows), len(rows)),
                                    question_not_yes=sum(r['question_supported'] != 'yes' for r in rows),
                                    evidence_not_yes=sum(r['evidence_supported'] != 'yes' for r in rows),
                                    referent_not_yes=sum(r['refers_to_answer'] != 'yes' for r in rows),
                                    tier_not_ok=sum(r['tier_ok'] != 'yes' for r in rows),
                                    tier_not_ok_pct=pct(sum(r['tier_ok'] != 'yes' for r in rows), len(rows)))
    return S


def cmd_assemble(args):
    st = load_state()
    acc = sorted((k for k, v in st['items'].items() if v['status'] == 'accepted'),
                 key=lambda k: st['items'][k]['class_idx'])
    write_jsonl(P(f'{FILE_PREFIX}_final.jsonl'), [final_record(st, k) for k in acc])
    failed = []
    for k, v in sorted(st['items'].items(), key=lambda kv: kv[1]['class_idx']):
        if v['status'] == 'failed':
            failed.append(dict(item=k, wnid=v['wnid'], answer=v['lemma'], image_path=v['image_path'],
                               fail_reason=v['fail_reason'],
                               attempts=[r for r in attempt_rows(st) if r['item'] == k]))
    write_jsonl(P(f'{FILE_PREFIX}_failed.jsonl'), failed)
    write_jsonl(P('attempts_all.jsonl'), attempt_rows(st))
    S = compute_stats(st)
    S['files'] = {f: sha256(P(f)) for f in (f'{FILE_PREFIX}_final.jsonl', f'{FILE_PREFIX}_failed.jsonl', 'attempts_all.jsonl')}
    dump_json(P('STATS.json' if FILE_PREFIX == 'tiered_1k' else f'{FILE_PREFIX}_STATS.json'), S)
    print(json.dumps({k: S[k] for k in ('items', 'first_type', 'final_type')}, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------- fab check
def fab_template():
    return code_blocks(FAB_TEMPLATE)[0]


def cmd_build_fab(args):
    st = load_state()
    if st['fab'].get('shards'):
        raise SystemExit('fab already built')
    acc = sorted((k for k, v in st['items'].items() if v['status'] == 'accepted'),
                 key=lambda k: st['items'][k]['class_idx'])
    rng = random.Random(f'{SEED}:fab')
    want = dict(reasoning=args.n_reasoning, spatial=args.n_spatial, recognition=args.n_recognition)
    pick = []
    for t in TIERS:
        pool = [k for k in acc if st['attempts'][st['items'][k]['final']]['gen']['type'] == t]
        pick += rng.sample(pool, min(want[t], len(pool)))
    rng.shuffle(pick)
    tpl = fab_template()
    rows = []
    for k in pick:
        it = st['items'][k]
        a = st['attempts'][it['final']]
        g = a['gen']
        p = (tpl.replace('{lemma}', it['lemma']).replace('{type}', g['type'])
                .replace('{question}', g['question']).replace('{evidence}', g['evidence']))
        rows.append(dict(item_id=f'F-{a["qid"]}', image_path=it['image_path'], prompt=p, item=k, type=g['type']))
    shards = []
    for i in range(0, len(rows), args.shard_size):
        sid = f'fab_{len(shards):02d}'
        write_jsonl(P('shards/fab', f'{sid}.manifest.jsonl'), rows[i:i + args.shard_size])
        shards.append(dict(id=sid, n=len(rows[i:i + args.shard_size]), built=now()))
    st['fab'] = dict(shards=shards, sample={r['item_id']: dict(item=r['item'], type=r['type']) for r in rows},
                     want=want, results={})
    save_state(st)
    print('fab sample', collections.Counter(r['type'] for r in rows), 'shards', len(shards))


def cmd_ingest_fab(args):
    st = load_state()
    res = {}
    for sh in st['fab']['shards']:
        for r in read_jsonl(P('shards/fab', f'{sh["id"]}.out.jsonl')):
            s = st['fab']['sample'][r['item_id']]
            res[r['item_id']] = dict(item=s['item'], type=s['type'], **{k: r[k] for k in (
                'question_supported', 'evidence_supported', 'refers_to_answer', 'verdict', 'tier_ok', 'reason', '_ts')})
    st['fab']['results'] = res
    save_state(st)
    c = collections.Counter((r['type'], r['verdict']) for r in res.values())
    print(f'fab results {len(res)}/{len(st["fab"]["sample"])}', dict(c))


CSS = ('body{font-family:sans-serif;max-width:1200px;margin:auto}table{border-collapse:collapse;width:100%}'
       'td{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:14px}img{max-width:360px;max-height:300px}'
       '.t{font-weight:bold}.fail{color:#b00}.pass{color:#070}.q{font-size:16px}')


def stage_image(src, name):
    os.makedirs(P('review', 'img'), exist_ok=True)
    dst = P('review', 'img', name)
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)      # copy rather than hard-link: review images can be edited without touching dataset files
        os.chmod(dst, 0o644)
    return f'img/{name}'


def row_html(st, k, idx, fab=None):
    it = st['items'][k]
    a = st['attempts'][it['final']]
    g = a['gen']
    hist = []
    for aid in it['attempts']:
        b = st['attempts'][aid]
        if b['gen'] and b['gen'].get('question') and aid != it['final']:
            guess = b['blind']['top3'][0] if b['blind'] else '-'
            hist.append(f'[{html.escape(b["gen"]["type"])}] {html.escape(b["gen"]["question"])} '
                        f'-> {html.escape(b["outcome"] or "")} (blind guess: {html.escape(guess)})')
    src = stage_image(it['image_path'], f'{a["qid"]}.jpg')
    fab_html = ''
    if fab:
        cls = 'pass' if fab['verdict'] == 'pass' else 'fail'
        fab_html = (f'<br><span class="{cls}">check {fab["verdict"]}</span> (question {fab["question_supported"]} / '
                    f'evidence {fab["evidence_supported"]} / refers to answer {fab["refers_to_answer"]} / '
                    f'tier label ok {fab.get("tier_ok", "-")}): '
                    f'{html.escape(fab["reason"])}')
    return (f'<tr><td>{idx}<br>{a["qid"]}</td><td><img src="{src}"></td><td>'
            f'<div class="t">[{g["type"]}] answer: {html.escape(it["lemma"])}</div>'
            f'<div class="q">Q: {html.escape(g["question"])}</div>'
            f'<div>evidence: {html.escape(g["evidence"])}</div>'
            + (f'<div>why_not_higher: {html.escape(g["why_not_higher"])}</div>' if g['why_not_higher'] else '')
            + (f'<div>image_issue: {html.escape(g["image_issue"])}</div>' if g['image_issue'] != 'none' else '')
            + f'<div>blind top3: {html.escape(", ".join(a["blind"]["top3"]))} ({a["blind"]["verdict"]})</div>'
            + (f'<div>rejected earlier drafts:<br>{"<br>".join(hist)}</div>' if hist else '')
            + fab_html + '<div>manual verdict: [ ] usable  [ ] fabricated  [ ] leaks  [ ] wrong referent  notes:</div></td></tr>')


def cmd_build_review(args):
    st = load_state()
    fab_items = {v['item'] for v in st['fab'].get('sample', {}).values()}
    acc = sorted((k for k, v in st['items'].items() if v['status'] == 'accepted' and k not in fab_items),
                 key=lambda k: st['items'][k]['class_idx'])
    rng = random.Random(f'{SEED}:review')
    quota = dict(reasoning=12, spatial=12, recognition=6)
    pick = []
    for t in TIERS:
        pool = [k for k in acc if st['attempts'][st['items'][k]['final']]['gen']['type'] == t]
        pick += rng.sample(pool, min(quota[t], len(pool)))
    if len(pick) < args.n:      # top up from the other tiers when a tier has too few
        rest = [k for k in acc if k not in pick]
        pick += rng.sample(rest, min(args.n - len(pick), len(rest)))
    pick.sort(key=lambda k: (TIERS.index(st['attempts'][st['items'][k]['final']]['gen']['type']),
                             st['items'][k]['class_idx']))
    st['review'] = pick
    save_state(st)
    intro = (f'Disjoint from the fabrication-check sample; tier-stratified random sample (seed {SEED}:review; '
             'reasoning 12 / spatial 12 / recognition 6). Images are the ImageNet RGB originals (used only for question '
             'writing; training/evaluation sees events only). Evidence and answer are for checking only and are not part '
             'of the question shown to models.')
    head = (f'<html><head><meta charset="utf-8"><title>Tiered questions: review page</title><style>{CSS}</style>'
            f'</head><body><h2>Tiered questions: manual review page ({len(pick)} questions, {now()[:10]})</h2>'
            f'<p>{intro}</p><table>')
    body = ''.join(row_html(st, k, i + 1) for i, k in enumerate(pick))
    open(P('review', 'review30.html'), 'w', encoding='utf-8').write(head + body + '</table></body></html>')
    # same content as markdown
    md = [f'# Tiered questions: manual review page ({len(pick)} questions, {now()[:10]})\n', intro + '\n']
    for i, k in enumerate(pick):
        it = st['items'][k]
        a = st['attempts'][it['final']]
        g = a['gen']
        md.append(f'## {i + 1}. [{g["type"]}] {it["lemma"]} ({a["qid"]})\n')
        md.append(f'![{a["qid"]}](img/{a["qid"]}.jpg)\n')
        md.append(f'- **Q**: {g["question"]}')
        md.append(f'- evidence: {g["evidence"]}')
        if g['why_not_higher']:
            md.append(f'- why_not_higher: {g["why_not_higher"]}')
        if g['image_issue'] != 'none':
            md.append(f'- image_issue: {g["image_issue"]}')
        md.append(f'- blind top3: {", ".join(a["blind"]["top3"])} ({a["blind"]["verdict"]})')
        for x in it['attempts']:
            b = st['attempts'][x]
            if x != it['final'] and b['gen'] and b['gen'].get('question'):
                md.append(f'- rejected earlier draft [{b["gen"]["type"]}] {b["gen"]["question"]} (blind guess: {b["blind"]["top3"][0]})')
        md.append('- manual verdict: [ ] usable  [ ] fabricated  [ ] leaks  [ ] wrong referent  notes:\n')
    open(P('review', 'review30.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    # fabrication-check page (all checked samples, failures first)
    res = st['fab'].get('results', {})
    if res:
        rows = sorted(res.values(), key=lambda r: (r['verdict'] != 'fail', TIERS.index(r['type']),
                                                    st['items'][r['item']]['class_idx']))
        head2 = (f'<html><head><meta charset="utf-8"><title>Fabrication check results</title><style>{CSS}</style></head><body>'
                 f'<h2>Fabrication check: {len(rows)} questions (checker looks at the RGB original; failures first)</h2><table>')
        body2 = ''.join(row_html(st, r['item'], i + 1, fab=r) for i, r in enumerate(rows))
        open(P('review', 'fabcheck_all.html'), 'w', encoding='utf-8').write(head2 + body2 + '</table></body></html>')
    print('review', len(pick), collections.Counter(st['attempts'][st['items'][k]['final']]['gen']['type'] for k in pick))


# ----------------------------------------------------------------------------- report tables
def cmd_tables(args):
    S = json.load(open(P('STATS.json'), encoding='utf-8'))
    L = []
    it = S['items']
    L.append(f"final {it['accepted']} / failed {it['failed']} / unsettled {it['other']} (total {it['total']}); fail reasons {it['fail_reasons']}\n")
    L.append('| tier | first-attempt n (%) | final n (% of final) | final % of all images | animal classes final % | non-animal classes final % |')
    L.append('|---|---|---|---|---|---|')
    g = S['final_type_by_group']
    for t in TIERS:
        f, z = S['first_type'][t], S['final_type'][t]
        L.append(f"| {t} | {f['n']} ({f['pct']}%) | {z['n']} ({z['pct_of_accepted']}%) | {z['pct_of_1000']}% | "
                 f"{g['animal'][t]}% | {g['non_animal'][t]}% |")
    L.append(f"\n(animal classes final n={g['animal']['n']}, non-animal n={g['non_animal']['n']})\n")
    L.append('| blind-check scope | tier | questions | top1 leak n (%) | top3 hit % | verdict |')
    L.append('|---|---|---|---|---|---|')
    keys = ['first_judged_per_image'] + sorted([k for k in S['blind'] if k.startswith('round_')],
                                               key=lambda k: int(k.split('_')[1])) + ['all_judged']
    for k in keys:
        for t in TIERS + ['all']:
            r = S['blind'][k][t]
            if not r['n']:
                continue
            L.append(f"| {k} | {t} | {r['n']} | {r['leak']} ({r['leak_pct']}%) | {r['top3_pct']}% | "
                     f"{r.get('verdicts', '')} |")
    R = S['retries']
    L.append(f"\nretries: counted-attempt histogram {R['counted_hist']}; attempts-per-image histogram {R['attempts_hist']}; "
             f"accepted after retry {R['accepted_after_retry']}; attempt outcomes {R['outcomes']}")
    L.append(f"downgrade paths {R['downgrade_paths']}")
    L.append(f"program-gate rejects {S['gate_rejects']}; image_issue {S['image_issue']}\n")
    if S.get('fabcheck'):
        L.append('| tier | checked n | fail n (%) | question not fully visible | evidence not fully visible | does not refer to answer | tier label wrong n (%) |')
        L.append('|---|---|---|---|---|---|---|')
        for t in TIERS + ['all']:
            r = S['fabcheck'][t]
            L.append(f"| {t} | {r['n']} | {r['fail']} ({r['fail_pct']}%) | {r['question_not_yes']} | {r['evidence_not_yes']} | "
                     f"{r['referent_not_yes']} | {r.get('tier_not_ok')} ({r.get('tier_not_ok_pct')}%) |")
    L.append('\n| tier | n | median words (Q1-Q3) | mean | min-max | histogram |')
    L.append('|---|---|---|---|---|---|')
    for t in TIERS + ['all']:
        q = S['length_final'][t]
        if q.get('n'):
            L.append(f"| {t} | {q['n']} | {q['median']} ({q['q1']}-{q['q3']}) | {q['mean']} | {q['min']}-{q['max']} | {q['hist']} |")
    st = S['style']
    L.append(f"\ntop-10 two-word openers {st['openers_top']}; distinct openers {st['distinct_openers']}; center/middle {st['center_middle_pct']}%; "
             f"duplicate questions {st['duplicate_questions']}")
    L.append(f"\ntimeline {json.dumps(S['timeline'], ensure_ascii=False)}")
    print('\n'.join(L))


# ----------------------------------------------------------------------------- verify
def cmd_verify(args):
    st = load_state()
    V = {}
    items = st['items']
    sample = read_jsonl(P('sample_1000.jsonl'))
    hashes = json.load(open(P('SAMPLE_HASHES.json')))
    V['1_sample'] = dict(n=len(sample), classes=len({r['wnid'] for r in sample}),
                         images=len({r['image_path'] for r in sample}),
                         sha_ok=sha256(P('sample_1000.jsonl')) == hashes['sample_1000_jsonl_sha256'],
                         img_hash_ok=all(sha256(r['image_path']) == r['img_sha256'] for r in sample),
                         npz_ok=all(os.path.isfile(r['event_npz_path']) for r in sample),
                         val_overlap=hashes['val_overlap'])
    V['1_sample']['PASS'] = (V['1_sample']['n'] == 1000 and V['1_sample']['classes'] == 1000 and
                             V['1_sample']['images'] == 1000 and V['1_sample']['sha_ok'] and
                             V['1_sample']['img_hash_ok'] and V['1_sample']['npz_ok'] and
                             not any(hashes['val_overlap'].values()))
    fin = read_jsonl(P(f'{FILE_PREFIX}_final.jsonl'))
    failed = read_jsonl(P(f'{FILE_PREFIX}_failed.jsonl'))
    scaff = load_scaffold()
    bad = []
    for r in fin:
        probs = t_io.question_problems(r['question'], r['wnid'])
        if probs or alias_hit(r['answer'], r['blind']['top3'][0]) or not r['evidence'] or r['type'] not in TIERS:
            bad.append(r['qid'])
        if gate_check(r['question'], scaff[r['wnid']]):
            bad.append(r['qid'])
    V['2_final_guards'] = dict(n_final=len(fin), n_failed=len(failed), bad=sorted(set(bad)),
                               PASS=not bad and len(fin) + len(failed) == len(items))
    V['3_no_dup'] = dict(dup_questions=len(fin) - len({norm_q(r['question']) for r in fin}),
                         dup_images=len(fin) - len({r['image_path'] for r in fin}))
    V['3_no_dup']['PASS'] = V['3_no_dup']['dup_images'] == 0
    V['4_all_items_settled'] = dict(statuses=dict(collections.Counter(v['status'] for v in items.values())))
    V['4_all_items_settled']['PASS'] = all(v['status'] in ('accepted', 'failed') for v in items.values())
    dump_json(P('VERIFY.json'), V)
    print(json.dumps(V, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    add_config_args(ap)
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('init'); s.add_argument('--force', action='store_true'); s.set_defaults(f=cmd_init)
    s = sp.add_parser('init-from-sample'); s.add_argument('--sample', required=True, help='sample JSONL file')
    s.set_defaults(f=cmd_init_from_sample)
    s = sp.add_parser('build-gen'); s.add_argument('--round', type=int, required=True)
    s.add_argument('--scope', choices=['pilot', 'rest', 'retry'], required=True)
    s.add_argument('--shard-size', type=int, default=25); s.set_defaults(f=cmd_build_gen)
    s = sp.add_parser('ingest-gen'); s.add_argument('--round', type=int, required=True)
    s.add_argument('--final', action='store_true', help='treat missing items as no output'); s.set_defaults(f=cmd_ingest_gen)
    s = sp.add_parser('build-blind'); s.add_argument('--round', type=int, required=True)
    s.add_argument('--shard-size', type=int, default=40); s.set_defaults(f=cmd_build_blind)
    s = sp.add_parser('ingest-blind'); s.add_argument('--round', type=int, required=True)
    s.add_argument('--final', action='store_true', help='send missing rows back to the blind queue'); s.set_defaults(f=cmd_ingest_blind)
    s = sp.add_parser('dispatch'); s.add_argument('--kind', choices=['gen', 'blind', 'fab'], required=True)
    s.add_argument('--round', type=int, default=0); s.add_argument('--incomplete-only', action='store_true')
    s.add_argument('--scope', default=None); s.set_defaults(f=cmd_dispatch)
    s = sp.add_parser('status'); s.set_defaults(f=cmd_status)
    s = sp.add_parser('assemble'); s.set_defaults(f=cmd_assemble)
    s = sp.add_parser('build-fab'); s.add_argument('--n-reasoning', type=int, default=60)
    s.add_argument('--n-spatial', type=int, default=60); s.add_argument('--n-recognition', type=int, default=20)
    s.add_argument('--shard-size', type=int, default=20); s.set_defaults(f=cmd_build_fab)
    s = sp.add_parser('ingest-fab'); s.set_defaults(f=cmd_ingest_fab)
    s = sp.add_parser('build-review'); s.add_argument('--n', type=int, default=30); s.set_defaults(f=cmd_build_review)
    s = sp.add_parser('verify'); s.set_defaults(f=cmd_verify)
    s = sp.add_parser('tables'); s.set_defaults(f=cmd_tables)
    a = ap.parse_args()
    apply_config(a)
    a.f(a)


if __name__ == '__main__':
    main()
