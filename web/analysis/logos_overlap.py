"""Lexical overlap only. Never merge labels based on a string match."""
import csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import unicodedata

DATA = Path(__file__).resolve().parents[1]/'data/slovo-full-study'


def normalize(x):
    s = unicodedata.normalize('NFC',' '.join(x.split())).strip(' !?.')
    return s if len(s)==1 else s.casefold()


def run(file):
    labels = set(json.loads((DATA/'series-d/config.json').read_bytes())['labels'])-{'no_event'}
    exact,approx = defaultdict(set),defaultdict(set)
    with file.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            lemma,g = row['lemma'],row['VSSign_group_ID']
            exact[lemma].add(g)
            approx[normalize(lemma)].add(g)
    groups = defaultdict(list)
    ambiguous,unmatched = {},[]
    for l in sorted(labels):
        ids = exact.get(l) or approx.get(normalize(l),set())
        if len(ids)==1:
            groups[next(iter(ids))].append(l)
        elif ids:
            ambiguous[l] = sorted(ids)
        else:
            unmatched.append(l)
    shared = {g:v for g,v in groups.items() if len(v)>1}
    counts = dict(labels=len(labels),exact=len(labels & exact.keys()),unique=sum(map(len,groups.values())),
                  ambiguous=len(ambiguous),unmatched=len(unmatched),groups=len(groups),
                  shared=len(shared),in_shared=sum(map(len,shared.values())))
    print(counts,unmatched[:25],list(shared.values())[:12],ambiguous)
    (DATA/'logos_overlap.json').write_text(json.dumps(dict(counts=counts,groups=groups,
        ambiguous=ambiguous,unmatched=unmatched,sha256=hashlib.sha256(file.read_bytes()).hexdigest()),
        ensure_ascii=False,indent=2))


if __name__=='__main__':
    run(Path(sys.argv[1]))
