"""Frozen Slovo label order -> dense VSSign IDs. -1 means no group target."""
import hashlib
import json
from pathlib import Path
import numpy as np

FILE = Path(__file__).with_name('logos_groups.json')


def label_hash(labels):
    return hashlib.sha256(json.dumps(labels,ensure_ascii=False).encode()).hexdigest()


def mapping(labels):
    cfg = json.loads(FILE.read_bytes())
    if cfg['label_hash']!=label_hash(labels):
        raise ValueError('Slovo label order differs from frozen Logos mapping')
    return cfg['group']


def metrics(y,p,groups):
    groups = np.array(groups)
    known = groups[y]>=0
    correct = y==p
    same = known & (groups[y]==groups[p])
    wrong = known & ~correct
    within = same & ~correct
    return dict(mapped=int(known.sum()),gloss_top1=float(correct[known].mean()) if known.any() else None,
                group_top1=float(same.sum()/known.sum()) if known.any() else None,
                errors=int(wrong.sum()),within=int(within.sum()),
                within_error_rate=float(within.sum()/wrong.sum()) if wrong.any() else None,
                unmapped_predictions=int((known & (groups[p]<0)).sum()))


if __name__=='__main__':
    from preprocessing.slovo_data import DATA
    d = json.loads((DATA/'logos_overlap.json').read_bytes())
    labels = json.loads((DATA/'series-d/config.json').read_bytes())['labels']
    ids = sorted(d['groups'],key=int)
    reverse = {label:i for i,g in enumerate(ids) for label in d['groups'][g]}
    groups = [reverse.get(label,-1) for label in labels]
    assert len(reverse)==979 and len(ids)==804 and groups.count(-1)==20
    FILE.write_text(json.dumps(dict(label_hash=label_hash(labels),source_hash=d['sha256'],
                                    original_ids=list(map(int,ids)),group=groups)))
