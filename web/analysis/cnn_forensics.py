"""Diagnostic replay on v1 train/val only. Counterfactuals never enter training."""
import json
from collections import Counter, defaultdict
import numpy as np
import torch
from scipy.spatial.distance import cdist
from architectures.cnn import Net
from preprocessing.slovo_data import DATA, PARTS, VERSION, OUT
from training.slovo_runtime import Sequences, config, collate

assert VERSION == 'v1'
torch.set_num_threads(2)
folder=DATA/'runs/cnn01'
pred={r['video_id']:r for r in json.loads((folder/'analysis/predictions.json').read_bytes())}
labels=config()[0]['labels']
state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
assert state['digest']==config()[1]
model=Net(len(labels))
model.load_state_dict(state['model'])
model.eval()
stats=np.load(OUT/'stats.npz')
mean,std=stats['mean'],stats['std']
cm=np.load(folder/'analysis/confusion.npz')['counts']
pairs=[(labels[i],labels[j]) for i,j in zip(*np.where(cm>=3)) if i!=j and 'no_event' not in (labels[i],labels[j])]
pairs.extend([('начать','начинать'),('обеспокоен','обеспокоенный'),('вниз','внизу'),('двенадцатый','двенадцать'),('Я','я'),('С','с')])
wanted={s for pair in pairs for s in pair}
clips=defaultdict(list)
records=[]
swap=np.r_[63:126,0:63,168:210,126:168,210:220,221,220,223,222,224]

def encode(raw):
    valid=np.repeat(raw[:,220:].astype(bool),[63,63,42,42,10],axis=1)
    z=raw.copy()
    z[:,:220]=(raw[:,:220]-mean)/std*valid
    return torch.tensor(z,dtype=torch.float32)

for part in PARTS[:2]:
    ds=Sequences(part)
    for j,r in enumerate(ds.rows):
        if r['label']=='no_event' or (part=='train' and r['label'] not in wanted):continue
        x,_=ds[j]
        raw=x.numpy().astype(float)
        raw[:,:220]=raw[:,:220]*std+mean
        mask=raw[:,220:].astype(bool)
        hands=raw[:,:126].reshape(-1,2,21,3)
        rel=raw[:,126:210].reshape(-1,2,21,2)
        if r['label'] in wanted:
            good=np.where(mask[:,2:4].any(1))[0]
            if len(good)>=4:
                t=good[np.linspace(0,len(good)-1,16).round().astype(int)]
                shape=hands[t]-hands[t,:,:1]
                size=np.linalg.norm(shape[:,:,9],axis=-1)
                shape=shape/np.maximum(size[:,:,None,None],.005)
                shape*=mask[t,:2,None,None]
                wrist=rel[t,:,0]*mask[t,2:4,None]
                clips[r['label']].append((r['signer'],wrist.flatten(),shape.flatten()))
        if part=='train':continue
        p=pred[r['video_id']]
        one=mask[:,:2].sum(1)==1
        pose=raw[:,210:220].reshape(-1,5,2)
        # Counterfactuals: swap slots or mask one feature group at a time.
        values=[x,encode(raw[:,swap])]
        for start,end in [(0,126),(126,210)]:
            variant=x.clone()
            variant[:,start:end]=0
            values.append(variant)
        records.append((r,values,[r['hand_frames']/r['frames'],len(x),mask[:,:2].all(1).mean(),
                          mask[:,0].sum()/max(1,mask[:,:2].sum()),mask[:,4].mean(),p['prob']]))
def infer(k):
    results=[]
    with torch.no_grad():
        for i in range(0,len(records),64):
            x,l,_,_=collate([(v[k],r) for r,v,_ in records[i:i+64]])
            results.extend(model(x,l).argmax(1).tolist())
    return np.array(results)
y=np.array([r['target'] for r,_,_ in records])
signers=np.array([r['signer'] for r,_,_ in records])
answers=np.stack([infer(k) for k in range(4)],1)
assert np.array_equal(answers[:,0],[pred[r['video_id']]['top'][0] for r,_,_ in records])
ok=answers==y[:,None]
features=np.array([v for _,_,v in records])
person=np.char.startswith(signers,'12c7911f')
others=~person
lines=['# Диагностика CNN v1','','Только жесты validation без no_event. Перестановка слотов и обнуление групп стандартизованных признаков служат диагностике чувствительности уже обученной сети. Они не измеряют эффект переобучения с другой архитектурой.','','|Группа|N|Top1|Смена слотов|Без XYZ|Без относительных XY|Покрытие|Кадры (медиана)|Две кисти|Доля слота 0|Поза|Уверенность|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
def row(name,sel,w=None):
    X=features[sel]
    vals=np.average(np.c_[ok[sel],X],axis=0,weights=w)
    cols=[f'{v:.1%}' for v in vals]
    cols[5]=str(np.median(X[:,1])) if w is None else '—'
    lines.append('|'+name+'|'+str(sel.sum())+'|'+'|'.join(cols)+'|')
row('12c7911f',person)
row('Все остальные',others)
for title,base in [('Все',np.ones(len(y),bool)),('Покрытие ≥75%',features[:,0]>=.75),('Обе кисти ≥50%',features[:,2]>=.5)]:
    a,b=person&base,others&base
    common=np.isin(y,np.intersect1d(y[a],y[b]))
    a &= common
    b &= common
    ca,cb=np.bincount(y[a],minlength=len(labels)),np.bincount(y[b],minlength=len(labels))
    row(title+' · участник',a)
    row(title+' · другие с тем же распределением меток',b,ca[y[b]]/cb[y[b]])
for name,sel in [('Низкое покрытие',features[:,0]<.75),('Одна кисть или смена',features[:,2]<.5),('Две кисти',features[:,2]>=.5),('Верно',ok[:,0]),('Ошибка',~ok[:,0])]:
    if (person&sel).any():row(name,person&sel)
lines.extend(['','## Пары','', 'Для каждого клипа train + val берутся 16 срезов с обнаруженной кистью и позой. Траектория запястий в единицах ширины плеч и форма кистей относительно запястья с нормировкой по длине до основания среднего пальца. Пропуски заполнены нулями. Для каждого клипа выбираются три ближайших примера других ID, решение большинством. Метрика — средняя полнота двух классов. Малое число ID, пропуски и различия слотов ограничивают выводы. Отдельно приведены ошибки CNN на val.','','|Пара|Клипы A+B|ID A+B|CNN A→B|CNN B→A|Запястья|Форма|Вместе|','|---|---:|---:|---:|---:|---:|---:|---:|'])
for a,b in pairs:
    ss,w,h=map(np.array,zip(*(clips[a]+clips[b])))
    target=np.arange(len(ss))>=len(clips[a])
    def distance(x):
        d=cdist(x,x)
        return d/max(np.median(d),1e-8)
    def score(d):
        d=d.copy()
        d[ss[:,None]==ss]=np.inf
        guess=target[d.argsort()[:,:3]].sum(1)>=2
        return np.mean([np.mean(guess[target==v]==v) for v in [0,1]])
    u,v=distance(w),distance(h)
    i,j=labels.index(a),labels.index(b)
    lines.append(f'|{a} / {b}|{len(clips[a])}+{len(clips[b])}|{len(set(ss[~target]))}+{len(set(ss[target]))}|{cm[i,j]}/{cm[i].sum()}|{cm[j,i]}/{cm[j].sum()}|{score(u):.1%}|{score(v):.1%}|{score(u+v):.1%}|')
lines.extend(['','## На каких ID повторяется ошибка','','|Пара|ID и число ошибок A → B|','|---|---|'])
for a,b in pairs:
    counts=Counter(r['signer'][:8] for r in pred.values() if r['label']==a and labels[r['top'][0]]==b)
    lines.append(f"|{a} → {b}|{', '.join(f'{k} × {v}' for k,v in counts.most_common()) or '—'}|")
lines.extend(['','## Все записи 12c7911f','','|Видео|Метка|Ответ|После смены слотов|Уверенность|Кадры с кистью|','|---|---|---|---|---:|---:|'])
for i in np.flatnonzero(person):
    r=records[i][0]
    lines.append(f"|{r['video_id']}|{r['label']}|{labels[answers[i,0]]}|{labels[answers[i,1]]}|{features[i,5]:.1%}|{r['hand_frames']}/{r['frames']}|")
(folder/'analysis/deep_dive.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
