"""Cross-signer motion separability, independent of the trained classifier."""
from preprocessing.slovo_data import *
from scipy.spatial.distance import cdist
from collections import defaultdict

audit=json.loads((DATA/'audit-full.json').read_text())
pairs=[('Я','я'),('С','с'),('Ё','Е'),('всё','все'),('веселый','весёлый'),('желтый','жёлтый')]
pairs += [(a,b) for _,a,b in audit['near_text_candidates']]
wanted={s for pair in pairs for s in pair}
db=defaultdict(list)
for r,h,p,m,w,height in clips([r for r in read() if r['gloss'] in wanted]):
    x,_=build_features(h,p,m,w,height)
    good=m[:,2] & m[:,:2].any(1)
    if good.sum()<4: continue
    # Pose wrists and elbows in shoulder units, plus hand shape relative to wrist.
    q=p[good,:,:2]*[w,height]
    span=np.maximum(np.linalg.norm(q[:,11]-q[:,12],axis=1),w*.04)
    arm=(q[:,[13,14,15,16]]-q[:,[11,12]].mean(1,keepdims=True))/span[:,None,None]
    hand=h[good,:,:,:2]*[w,height]
    shape=(hand-hand[:,:,:1])/span[:,None,None,None]
    t=np.linspace(0,len(q)-1,16).round().astype(int)
    db[r['gloss']].append((r['signer_id'],arm[t].flatten(),shape[t].flatten()))
lines=['# Различимость движений в Slovo','','Доля правильных ответов при выборе из двух меток по трём ближайшим записям других исполнителей. 16 равномерных срезов кадров с рукой и позой, координаты относительно плеч. Вторая оценка добавляет форму кистей с равным весом после нормировки расстояний. Пропуски и порядок слотов могут влиять. Исключены записи с менее чем четырьмя пригодными кадрами. Это диагностика выборки, не лингвистическая экспертиза. Использованы все части, включая test, результаты не применяются для выбора модели.','','|Пара|Записей|Руки до запястий|С кистями|','|---|---:|---:|---:|']
for a,b in pairs:
    s,arm,shape=map(np.array,zip(*(db[a]+db[b])))
    y=np.arange(len(s))>=len(db[a])
    def norm(x):
        d=cdist(x,x)
        return d/np.median(d)
    def acc(d):
        d[s[:,None]==s]=np.inf
        pred=y[d.argsort()[:,:3]].sum(1)>=2
        return np.mean([np.mean(pred[y==i]==i) for i in (0,1)])
    d=norm(arm)
    lines.append(f'|{a} / {b}|{len(db[a])}+{len(db[b])}|{acc(d):.0%}|{acc(d+norm(shape)):.0%}|')
print(*lines[5:],sep='\n')
(DATA/'pairs.md').write_text('\n'.join(lines)+'\n')
