"""Read metrics only. Never deserialize checkpoints."""
import sys,json,zipfile
from collections import Counter
from analysis.mirror_scan import ROOT,DATA

def run(path):
 val={r['video_id']:r for r in json.loads((DATA/'balanced-v2/prepared/val.json').read_bytes())}
 flags={r['uid']:r for r in map(json.loads,open(ROOT/'all-hands.jsonl'))}
 runs={}
 with zipfile.ZipFile(path) as z:
  for f in z.namelist():
   if not f.endswith('/history.jsonl'):continue
   base=f.rsplit('/',1)[0]
   hist=[json.loads(line) for line in z.read(f).splitlines()]
   best=max(hist,key=lambda e:e['val']['macro_f1'])
   pred=json.loads(z.read(base+'/best_val.json'))['predictions']
   assert len(pred)==len(val) and {p['video_id'] for p in pred}==set(val)
   assert all(p['target']==val[p['video_id']]['target'] for p in pred)
   def score(keep):
    a=[p['target']==p['prediction'] for p in pred if val[p['video_id']]['label']!='no_event' and keep(flags[p['video_id']])]
    return [len(a),sum(a),round(sum(a)/len(a),5)] if a else []
   assert abs(sum(p['target']==p['prediction'] for p in pred)/len(pred)-best['val']['top1'])<1e-6
   runs[base.split('/')[-1]]=dict(completed=base+'/completed.json' in z.namelist(),epochs=len(hist),best_epoch=best['epoch'],val=best['val'],train=best['train'],switch=score(lambda r:r['before']),no_switch=score(lambda r:not r['before']))
 for k,v in runs.items():print(k,v['switch'],v['no_switch'])
 (ROOT/'gpu.json').write_text(json.dumps(runs,indent=2))
if __name__=='__main__':run(sys.argv[1])
