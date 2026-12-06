#!/usr/bin/env python3
"""Program gate for generated questions (string-level answer-leak check).

Usage:
    python3 gate.py <gen_output.json> <kept_out.json> <dropped_out.json> [--scaffold PATH]

gen_output.json: [{"wnid", "answer", "image_path", "quality", "question"}, ...]
(records with quality != "pass" are skipped)

Gate rules:
1. Class name / banned terms / sibling class names are matched as whole phrases (word boundaries).
2. "Distinctive words" of the class name are matched at word level, including inflected variants
   (plural / dropped e / -ing / -ed / y->i). A distinctive word is a class-name word that is not a
   stop word and does not also occur in a sibling class name or hypernym (a shared word is a
   generic family word, e.g. "frog" in a frog class whose siblings all contain "frog").
Note: class names must be normalised before scoring (underscore vs space, case); the class list
uses the underscore format of imagenet_class_index.json, scaffold lemmas use spaces.
"""
import argparse
import json
import os
import re

DEFAULT_SCAFFOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'imagenet_query_scaffold.json')
STOP = {'and', 'or', 'the', 'a', 'of', 'in', 'on', 'with', 'to', 'for'}

def variants(w: str) -> set:
    vs = {w}
    if len(w) > 3:
        vs |= {w + 's', w + 'es', w.rstrip('e'), w.rstrip('e') + 'ing', w[:-1] + 'i', w + 'ed'}
    return vs

def wset(s: str) -> set:
    return {w for w in re.findall(r'[a-z]+', s.lower()) if len(w) > 3 and w not in STOP}

def gate(question: str, scaff: dict) -> str | None:
    """Return the matched leak term, or None."""
    text = ' ' + re.sub(r'[^a-z ]', ' ', question.lower()) + ' '
    sib_words, hyper_words = set(), set()
    for s in scaff['siblings']:
        sib_words |= wset(s)
    for h in scaff['hypernyms']:
        hyper_words |= wset(h)
    for phrase in [scaff['lemma']] + list(scaff['banned_terms']) + list(scaff['siblings']):
        p = phrase.lower().strip()
        if len(p) > 3 and re.search(r'(?<![a-z])' + re.escape(p) + r'(?![a-z])', text):
            return phrase
    for w in wset(scaff['lemma']):
        if w in sib_words or w in hyper_words:
            continue
        if any(f' {v} ' in text for v in variants(w)):
            return w
    return None

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('gen_output')
    ap.add_argument('kept_out')
    ap.add_argument('dropped_out')
    ap.add_argument('--scaffold', default=DEFAULT_SCAFFOLD, help='imagenet_query_scaffold.json (default: data/ next to this script)')
    args = ap.parse_args()
    scaffold = json.load(open(args.scaffold))
    by_wnid = {r['wnid']: r for r in scaffold}
    kept, dropped = [], []
    for rec in json.load(open(args.gen_output)):
        if rec.get('quality') != 'pass':
            continue
        scaff = by_wnid[rec['wnid']]
        hit = gate(rec['question'], scaff)
        item = {'wnid': rec['wnid'], 'answer': rec['answer'],
                'image_path': rec.get('image_path'), 'question': rec['question']}
        (dropped if hit else kept).append({**item, **({'hit': hit} if hit else {})})
    json.dump(kept, open(args.kept_out, 'w'), ensure_ascii=False, indent=1)
    json.dump(dropped, open(args.dropped_out, 'w'), ensure_ascii=False, indent=1)
    print(f'gate: kept {len(kept)}, dropped {len(dropped)}')
    for d in dropped:
        print(f"  DROP [{d['answer']}] hit={d['hit']}: {d['question'][:70]}")


if __name__ == '__main__':
    main()
