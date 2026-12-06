#!/usr/bin/env python3
"""Build the WordNet 3.0 synonym + full hypernym-closure table for the 1000 ImageNet classes.

The scaffold (data/imagenet_query_scaffold.json) only stores 4-10 nearby hypernyms, which misses
distant ones such as "vehicle" or "dog". This table is generated once; the question gate in
t_io.py only reads the resulting JSON (wordnet_hypernyms.json).

Requires nltk with the WordNet 3.0 corpus (set NLTK_DATA if it is not in a default location):

  python3 make_wordnet_hypernyms.py [--class-index ../evaluation/imagenet_class_index.json] [--out wordnet_hypernyms.json]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--class-index', default=os.path.join(HERE, '..', 'evaluation', 'imagenet_class_index.json'))
    ap.add_argument('--out', default=os.path.join(HERE, 'wordnet_hypernyms.json'))
    args = ap.parse_args()
    from nltk.corpus import wordnet as wn
    assert wn.get_version() == '3.0', wn.get_version()
    ci = json.load(open(args.class_index, encoding='utf-8'))
    out = {}
    for i in range(1000):
        w = ci[str(i)][0]
        s = wn.synset_from_pos_and_offset('n', int(w[1:]))
        names = set()
        for h in s.closure(lambda x: x.hypernyms() + x.instance_hypernyms()):
            for l in h.lemma_names():
                names.add(l.replace('_', ' ').lower())
        out[w] = dict(synset=s.name(), lemmas=sorted({l.replace('_', ' ').lower() for l in s.lemma_names()}),
                      hypernyms=sorted(names))
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=0, sort_keys=True)
    print('wrote', args.out, len(out))


if __name__ == '__main__':
    main()
