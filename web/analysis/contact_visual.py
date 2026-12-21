"""Exploratory visual review of the fixed randomized overlay pages. No expert labels."""
from collections import Counter
import json,hashlib
from analysis.contact_review import render
from analysis.contact_score import D

# Grossly misplaced skeleton, duplicate on one hand, or incompatible visible shape.
bad={5,16,19,21,25,27,31,32,33,37,42,50,55,56,60,63,64,70,71,74,75,85,88,90,92,94,104,108,109,114,115,117,118}
# Plausible gross localization on two distinct hands. Not 42-point ground truth.
ok={0,1,2,3,4,7,9,10,12,13,14,15,18,20,23,24,26,28,29,30,34,36,40,43,44,45,46,48,51,52,53,57,58,61,62,66,67,69,73,76,77,78,79,80,81,82,84,86,87,89,95,96,97,98,99,100,101,102,103,106,107,110,112,116,120,124}
assert not bad & ok

if __name__=='__main__':
    rows=json.loads((D/'scores.json').read_bytes())
    dest=D/'review'
    dest.mkdir(exist_ok=True)
    render([r for r in rows if r['group']=='loss'],dest)
    keys=json.loads((dest/'index.json').read_bytes())
    if hashlib.sha256((dest/'index.json').read_bytes()).hexdigest()!='478d62ee266c84347c855b2cf86ad96b1b6ba0b9737222b425e995ed94f58eb7':
        raise ValueError('Changed review order or predictions. Re-assess visually.')
    results=[dict(index=i,uid=u,method=k,frame=t,rating='bad' if i in bad else 'ok' if i in ok else 'unclear')
             for i,(u,k,t) in enumerate(keys)]
    print(Counter((r['method'],r['rating']) for r in results))
    (dest/'visual.json').write_text(json.dumps(results,indent=2))
