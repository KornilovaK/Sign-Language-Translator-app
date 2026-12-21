"""Compare detector visibility with teaching descriptions. No relabelling."""
import json
from collections import defaultdict, Counter
from statistics import median
import numpy as np
from analysis.mirror_scan import ROOT, DATA


def main():
    labels = {r['video_id']: r['source_gloss'] for r in
              json.loads((DATA/'balanced-v2/train.json').read_bytes())
              if r['source_gloss'] != 'no_event'}
    observations = defaultdict(list)
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids, offsets, masks = z['video_id'], z['offsets'], z['masks']
            for i, uid in enumerate(ids.tolist()):
                if uid not in labels:
                    continue
                m = masks[offsets[i]:offsets[i+1], :2].astype(bool)
                observations[labels[uid]].append(dict(uid=uid, frames=len(m),
                    both=float(m.all(1).mean()), neither=float((~m.any(1)).mean())))
    assert len(set(x['uid'] for rows in observations.values() for x in rows)) == len(labels)
    result = []
    for entry in json.loads((ROOT/'lexicon.json').read_bytes()):
        label = entry['label']
        rows = observations[label]
        assert len(rows)==entry['train']
        rule = entry['rule']
        count = 1 if rule.startswith(('Одна ', 'Вариант одной')) else 2 if rule.startswith('Две ') else None
        proportions = [x['both'] for x in rows]
        result.append(dict(label=label, description=rule, links=entry['links'],
            expected_hands_for_variant=count, anatomical_side=None,
            dictionary_video_checked=False, expert_verified=False,
            median_both=median(proportions) if rows else None,
            majority_both=sum(p>.5 for p in proportions), train=rows))
    (ROOT/'rsl-pilot.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(len(result), len(labels),Counter(r['expected_hands_for_variant'] for r in result))
    for r in result:
        if r['expected_hands_for_variant']:
            print(r['label'],r['expected_hands_for_variant'],r['majority_both'],len(r['train']),round(r['median_both'],2))


if __name__=='__main__':
    main()
