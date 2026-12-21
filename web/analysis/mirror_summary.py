"""Summarize signals, never assign absolute orientation from user ID."""
from collections import Counter,defaultdict
import csv,json
import numpy as np
from analysis.mirror_scan import DATA,ROOT

def read(f):return json.loads((ROOT/f).read_bytes())
def lines(f):return [json.loads(x) for x in (ROOT/f).read_text().splitlines()]
hands={r['uid']:r for r in lines('all-hands.jsonl')}
ann={r['attachment_id']:r for r in csv.DictReader(open(DATA/'author_annotations.csv'),delimiter='\t')}
train=[r for r in hands.values() if r['train']]
print('N,train',len(hands),len(train))
for key in ['before','after','changed']:
 print(key,sum(len(r[key]) for r in train),sum(bool(r[key]) for r in train))
print('new, worse, change without initial flag',sum(not r['before'] and bool(r['after']) for r in train),sum(len(r['after'])>len(r['before']) for r in train),sum(not r['before'] and bool(r['changed']) for r in train))
for both in [0,1]:
 x=np.array([r['bench'] for r in train if 'bench' in r and r['bench'][0]==both])
 _,n,pos,clean,tp,fp,exact=x.sum(0)
 print('bench',both,len(x),n,pos,clean,tp,fp,exact,'precision recall exact',tp/(tp+fp),tp/pos,exact/len(x))
 print('per length',[(k,int((x[:,2]==k).sum()),x[x[:,2]==k,6].mean()) for k in [1,3,6]])
scene={};rel=[]
for path in sorted(ROOT.glob('scenes_[0-9]*.json')):
 scene.update(read(path.name));rel.extend(read(path.name.replace('scenes_', 'relative_')))
anchors=read('anchors.json') if (ROOT/'anchors.json').exists() else {}
print('whole',[(k,sum(len(r[k]) for r in hands.values()),sum(bool(r[k]) for r in hands.values())) for k in ['before','after','changed']])
assert set(scene)==set(hands)==set(ann) and len(scene)==20400
groups=defaultdict(list);users=defaultdict(list)
for u,(person,g,_) in scene.items():
 groups[g].append(u);users[person].append(u)
print('groups',len(groups),Counter(min(5,len(v)) for v in groups.values()),'users',len(users),'multiple',sum(len({scene[u][1] for u in us})>1 for us in users.values()))
def side(u):return hands[u]['side'] if ann[u]['text']!='no_event' else -1
def counts(us):return np.bincount([side(u) for u in us if side(u)>=0],minlength=2)
def major(us):
 c=counts(us)
 return int(c.argmax()) if c.sum()>=5 and c.max()>=.8*c.sum() else -1
print('side',Counter(map(side,scene)))
for name,sets in [('user',users),('scene',groups)]:
 cs=np.array([counts(v) for v in sets.values()]);ok=cs.sum(1)>=5
 print(name,'n>=5, mixed, at least 2 each, minority, total',ok.sum(),(cs[ok].min(1)>0).sum(),(cs[ok].min(1)>1).sum(),cs[ok].min(1).sum(),cs[ok].sum())
print('links by id',Counter(scene[a][0][:8] for a,b,*_ in rel))
print('anchors user',len(set(scene[u][0] for u in anchors)),sum(len(set(anchors[v] for v in us if v in anchors))>1 for us in users.values()))
print('anchor group conflicts',sum(len(set(anchors[v] for v in us if v in anchors))>1 for us in groups.values()))
print('users with both majorities',sum({0,1}<=set(major(groups[scene[u][1]]) for u in us) for us in users.values()))
linked={g for a,b,*_ in rel for g in [a,b]}
print('relative pairs,groups,clips,users',len(rel),len(linked),sum(len(groups[g]) for g in linked),len({scene[g][0] for g in linked}))
print('opposite among strong',Counter(major(groups[a])!=major(groups[b]) for a,b,*_ in rel if min(major(groups[a]),major(groups[b]))>=0))
for prefix in ['1249c53c','0ffb6d63','3660c212','5290f49b']:
 u=next(k for k in scene if k.startswith(prefix));g=scene[u][1];print(prefix,g[:8],len(groups[g]),counts(groups[g]),[r for r in rel if g in r[:2]][:2])
pred=json.loads((DATA/'runs/cnn01/analysis/predictions.json').read_bytes())
def compare(pred):
 c=defaultdict(list)
 for p in pred:
  u=p['video_id'];s=side(u)
  if ann[u]['text']=='no_event':continue
  person,g,_=scene[u];good=p['target']==(p['top'][0] if 'top' in p else p['prediction'])
  c['all'].append(good);
  if u in anchors:c[anchors[u]].append(good)
  c['linked',g in linked].append(good)
  if s<0:continue
  for label,vs in [('user',users[person]),('scene',groups[g])]:
   ref=major([v for v in vs if v!=u])
   if ref>=0:c[label,s==ref].append(good)
 for k,v in c.items():print(k,len(v),sum(v),round(np.mean(v),4))
compare(pred)
if (ROOT/'text.jsonl').exists():
 text=lines('text.jsonl')
 print('text',len(text),sum(r[1]>0 for r in text),Counter(tuple(sorted(set(t[0] for t in words))) for u,n,words in text if words))
with (ROOT/'review.csv').open('w',encoding='utf-8-sig') as f:
 writer=csv.writer(f);writer.writerow(['video_id','user_id','label','scene','relative_candidate','single_side_proxy','orientation','before','after','flips'])
 for u,(person,g,_) in scene.items():
  h=hands[u];writer.writerow([u,person,ann[u]['text'],g,g in linked,side(u),anchors.get(u,'unknown'),h.get('before',''),h.get('after',''),h.get('changed','')])

with (ROOT/'pairs.json').open('w') as f:json.dump(sorted(rel,key=lambda x:-x[2]),f)

# Same population at both resolutions. Leave the evaluated observation out.
def references(us,u):
 return major([v for v in us if v!=u])
matched=[];paired=defaultdict(list);acc=defaultdict(lambda:defaultdict(list))
for u,(person,g,_) in scene.items():
 s=side(u)
 if s<0:continue
 x,y=references(users[person],u),references(groups[g],u)
 if x>=0 and y>=0:matched.append([x!=s,y!=s])
 paired[person,ann[u]['text']].append((s,g))
print('matched minority',len(matched),np.sum(matched,axis=0))
from itertools import combinations
print('same label same user',Counter((g==h,a!=b) for vals in paired.values() for (a,g),(b,h) in combinations(vals,2)))
for p in pred:
 u=p['video_id'];s=side(u);person=scene[u][0];ref=references(users[person],u)
 if s>=0 and ref>=0:acc[person][s==ref].append(p['target']==p['top'][0])
deltas=[np.mean(v[True])-np.mean(v[False]) for v in acc.values() if v[True] and v[False]]
print('within user',len(deltas),np.mean(deltas),np.quantile(np.random.default_rng(704).choice(deltas,(10000,len(deltas))).mean(1),[.025,.975]))
print('user with anchors in different orientations',[(p[:8],Counter(anchors[u] for u in us if u in anchors)) for p,us in users.items() if len({anchors[u] for u in us if u in anchors})>1])
