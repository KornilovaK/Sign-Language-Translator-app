"""Score independent frame annotations. Omitted/ambiguous cases are not negatives."""
from collections import Counter
import json,sys
from analysis.mirror_scan import ROOT

def score(records, rows, proposals):
    out=Counter()
    for uid,annotation in records.items():
        row=rows[uid]
        if not row['train']:
            raise ValueError('Expected train records only')
        clean={int(i):x for i,x in annotation['frames'].items() if not x['seenEvidence']}
        if not clean:
            continue
        truth=annotation['orientation']
        pred=proposals.get(uid,{}).get('proposal','unknown')
        if truth!='unknown' and annotation['why'] in ('text','original'):
            out['orientation_known']+=1
            if pred!='unknown':
                out['orientation_decided']+=1
                out['orientation_correct']+=int(pred==truth)
        changed=set(row['changed'])
        for i,x in clean.items():
            if i<=0 or i>=row['n'] or x['event'] not in ('stable','different','swap'):
                out['ignored']+=1
                continue
            swap=x['event']=='swap'
            adjustment=(i in changed)!=((i-1) in changed)
            for name,decision in [('raw',i in row['before']),('correction',adjustment)]:
                out[name+'_'+('T' if decision==swap else 'F')+('P' if decision else 'N')]+=1
    for name in ['raw','correction']:
        tp,fp,fn=(out[name+'_'+k] for k in ['TP','FP','FN'])
        out[name+'_precision']=tp/(tp+fp) if tp+fp else None
        out[name+'_recall']=tp/(tp+fn) if tp+fn else None
    return dict(out)

if __name__=='__main__':
    rows={x['uid']:x for x in map(json.loads,open(ROOT/'all-hands-v2.jsonl'))}
    print(json.dumps(score(json.load(open(sys.argv[1],encoding='utf8'))['records'],rows,
                           json.loads((ROOT/'transfer.json').read_bytes())),indent=2))
