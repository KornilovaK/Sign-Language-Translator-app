"""Report applicability separately from the risk threshold and RGB agreement."""
from collections import Counter
import json
import numpy as np
from analysis.natural_gaps import RESULT


def run():
    report={}
    for name in ('bounded','pilot'):
        rows=json.loads((RESULT/f'{name}.json').read_bytes())
        scored=[r for r in rows if 'risk' in r]
        report[name]=dict(total=len(rows),clips=len({x['uid'] for x in rows}),
            reasons=dict(Counter(r['status'] for r in rows)),
            accepted={str(t):sum(x['risk']<=t for x in scored) for t in (.05,.1,.2)},
            length_accepted=dict(Counter(x['length'] for x in scored if x['risk']<=.05)))
    rows=json.loads((RESULT/'rgb.json').read_bytes())
    for accept in (True,False):
        sub=[r for r in rows if (r['risk']<=.05)==accept]
        err=np.array([r['error'] for r in sub if r['error'] is not None])
        report['accepted_rgb' if accept else 'declined_rgb']=dict(n=len(sub),matched=len(err),
            median=float(np.median(err)),within05=int((err<.05).sum()))
    (RESULT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=='__main__':
    run()
