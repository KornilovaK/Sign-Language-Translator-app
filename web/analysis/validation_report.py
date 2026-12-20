"""Replay the frozen validation split, without loading test or updating weights."""
import argparse
import json
from collections import Counter
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader
from training.variants import build_model
from training.slovo_runtime import Sequences, collate, config
from preprocessing.slovo_data import DATA, OUT


@torch.inference_mode()
def replay(run):
    torch.set_num_threads(2)
    folder = DATA/'runs'/run
    out = folder/'analysis'
    out.mkdir(exist_ok=True)
    state = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
    cfg, digest = config()
    labels = cfg['labels']
    assert digest == state['digest'] and labels == state['labels'] and not state['smoke']
    model = build_model(state.get('model_name','cnn'),len(labels),state.get('geometry',False),relations=state.get('relations',False))
    model.load_state_dict(state['model'])
    model.eval()
    ds = Sequences('val')
    predictions = []
    for x, lengths, y, rows in DataLoader(ds, 32, collate_fn=collate):
        z = model(x, lengths)
        probs, ids = z.softmax(1).topk(5)
        for r, p, idx in zip(rows, probs.tolist(), ids.tolist()):
            predictions.append(dict(**r, top=idx, prob=p[0]))
    y = np.array([r['target'] for r in predictions])
    g = np.array([r['top'][0] for r in predictions])
    m = np.zeros((len(labels),len(labels)), dtype=int)
    np.add.at(m,(y,g),1)
    saved = json.loads((folder/'best_val.json').read_bytes())
    assert m.sum()==len(ds) and all(m[i,j]==n for i,j,n in saved['confusion'])
    np.savez_compressed(out/'confusion.npz', counts=m, labels=labels)
    (out/'predictions.json').write_text(json.dumps(predictions,ensure_ascii=False),encoding='utf8')
    events=EventAccumulator(str(folder)).Reload()
    curves={k:{e.step:e.value for e in events.Scalars(k)} for k in
            ['train/loss','val/loss','train/top1','val/top1','val/macro_f1','val/top5']}
    (out/'curves.json').write_text(json.dumps(curves))
    print(out, m.trace(),len(y),state['epoch'],flush=True)
    return out




def summarize(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=json.loads((out/'predictions.json').read_bytes())
    c=json.loads((out/'curves.json').read_bytes())
    m=np.load(out/'confusion.npz')
    labels=m['labels'].tolist()
    cm=m['counts']
    bg=labels.index('no_event')
    y=np.array([r['target'] for r in rows])
    g=np.array([r['top'][0] for r in rows])
    ok=y==g
    who=np.array([r['signer'] for r in rows])
    coverage=np.array([r['hand_frames']/r['frames'] for r in rows])
    frames=np.array([r['frames'] for r in rows])
    prob=np.array([r['prob'] for r in rows])
    top=np.array([r['target'] in r['top'] for r in rows])
    gesture=y!=bg
    counts=cm.sum(1)
    hits=cm.diagonal()
    train=Counter(r['target'] for r in json.loads((OUT/'train.json').read_bytes()))
    errors=cm.copy()
    np.fill_diagonal(errors,0)
    pairs=[divmod(int(i),len(labels)) for i in errors.argsort(axis=None)[::-1] if errors.flat[i]>0]
    # Descriptive checks only. Never alter the reference predictions.
    lines=['# Валидация · '+out.parent.name,'','Строки матрицы — истинные классы, столбцы — ответы. В таблицах рук достаточно обнаружения одной кисти. Частоты рассчитаны по исходным клипам.','']
    def section(title,head):
        lines.extend(['','## '+title,'','|'+head+'|','|'+'---|'*(head.count('|')+1)])
    def add(*fields):lines.append('|'+'|'.join(map(str,fields))+'|')
    def pct(v):return f'{v:.1%}'
    section('Эпохи','Эпоха|Train CE|Val CE|Train top1|Val top1|Val macro F1|Val top5')
    for k in c['val/loss']:
        add(k,*[f'{v[k]:.4f}' for v in c.values()])
    print('best loss',min(c['val/loss'].items(),key=lambda x:x[1]),'zero',sum(hits==0),sum((hits==0)&(counts>=5)), 'wrong confident',sum((prob>.9)&~ok),sum(prob>.9))
    # Same-label accuracy on all other validation signers.
    section('Исполнители без no_event','ID|Верно/всего|Top1|Top5|Те же метки у других¹|Покрытие рук|Медиана кадров')
    records=[]
    for person in set(who):
        sel=(who==person)&gesture
        n=np.bincount(y[sel],minlength=len(labels))
        good=np.bincount(y[sel&ok],minlength=len(labels))
        common=(counts>n)&(n>0)
        expected=np.average((hits-good)[common]/(counts-n)[common],weights=n[common])
        records.append((ok[sel].mean(),person,sel,expected))
    for acc,person,sel,expected in sorted(records):
        add(person,f'{ok[sel].sum()}/{sel.sum()}',pct(acc),pct(top[sel].mean()),pct(expected),pct(coverage[sel].mean()),np.median(frames[sel]))
    lines.append('\n¹ Средняя точность других исполнителей на тех же метках с весами по частоте меток у данного человека. Метки без других исполнителей исключены из сравнения.')
    section('Диагностика жестов без no_event','Условие|Верно/всего|Top1|Top5')
    for name,z in [('Все',gesture),('Нет кистей',coverage==0),('0–25%',(coverage>0)&(coverage<.25)),('25–50%',(coverage>=.25)&(coverage<.5)),('50–75%',(coverage>=.5)&(coverage<.75)),('75–100%',coverage>=.75),('До 30 кадров',frames<30),('30–59 кадров',(frames>=30)&(frames<60)),('60+ кадров',frames>=60),('Высокая уверенность >90%',prob>.9)]:
        sel=z&gesture
        if sel.any():add(name,f'{ok[sel].sum()}/{sel.sum()}',pct(ok[sel].mean()),pct(top[sel].mean()))
    section('Устойчивость результата','Срез|Верно/всего|Top1|Top5')
    dominant=Counter(who[gesture]).most_common(1)[0][0]
    letters=np.array([len(labels[i])==1 and labels[i].isupper() for i in y])
    for name,sel in [('Без крупнейшего исполнителя',gesture&(who!=dominant)),('Заглавные буквы',letters),('Остальные жесты',gesture&~letters)]:
        add(name,f'{ok[sel].sum()}/{sel.sum()}',pct(ok[sel].mean()),pct(top[sel].mean()))
    section('Исполнители при хорошем покрытии рук','ID|Верно/всего|Top1|На тех же метках у других|Парные примеры')
    for acc,person,_,expected in sorted(records):
        valid=gesture&(coverage>=.75)
        sel=(who==person)&valid
        other=valid&(who!=person)
        nc=np.bincount(y[other],minlength=len(labels))
        hc=np.bincount(y[other&ok],minlength=len(labels))
        matched=sel&(nc[y]>0)
        if matched.any():
            add(person[:8],f'{ok[matched].sum()}/{matched.sum()}',pct(ok[matched].mean()),pct((hc[y[matched]]/nc[y[matched]]).mean()),matched.sum())
    section('Пары из аудита','A|B|A → B|B → A')
    audit=DATA/'audit-full.json'
    candidates=[('Я','я'),('С','с'),('Ё','Е'),('всё','все')]
    if audit.exists():
        candidates.extend((a,b) for _,a,b in json.loads(audit.read_bytes())['near_text_candidates'])
    for a,b in candidates:
        if a in labels and b in labels:
            i,j=labels.index(a),labels.index(b)
            add(a,b,f'{cm[i,j]}/{counts[i]}',f'{cm[j,i]}/{counts[j]}')
    section('Самые частые ошибки','Жест|Ответ|Ошибок|Всего|Обратно')
    for i,j in pairs[:50]:add(labels[i],labels[j],errors[i,j],counts[i],errors[j,i])
    section('Классы по возрастанию полноты','Метка|Верно/всего|Train|Recall|Top5|Покрытие рук|Частая ошибка|Случаев')
    for i in sorted(range(len(labels)),key=lambda i:(hits[i]/counts[i],-counts[i],labels[i])):
        j=errors[i].argmax()
        add(labels[i],f'{hits[i]}/{counts[i]}',train[i],pct(hits[i]/counts[i]),pct(top[y==i].mean()),pct(coverage[y==i].mean()),labels[j] if errors[i,j] else '—',errors[i,j])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for idx,key in enumerate(['loss','top1']):
        for part in ('train','val'):
            v=c[part+'/'+key]
            ax[idx].plot(list(map(int,v)),list(v.values()),label=part)
        ax[idx].set(title=key,xlabel='Эпоха')
        ax[idx].legend()
    fig.tight_layout()
    fig.savefig(out/'curves.png',dpi=140)
    keep=list(dict.fromkeys(t for i,j in pairs if bg not in (i,j) for t in (i,j)))[:22]
    for name,ids in [('frequent',keep),('full',list(range(len(labels))))]:
        fig,ax=plt.subplots(figsize=(11,10))
        a=cm[np.ix_(ids,ids)]
        ax.imshow(a if name=='frequent' else np.log1p(a),cmap='Blues',interpolation='nearest')
        if name=='frequent':
            for i,j in zip(*np.nonzero(a)):ax.text(j,i,str(a[i,j]),ha='center',va='center',color='white' if a[i,j]>a.max()/2 else 'black')
            ax.set_xticks(range(len(ids)),[labels[i] for i in ids],rotation=65,ha='right')
            ax.set_yticks(range(len(ids)),[labels[i] for i in ids])
        ax.set(xlabel='Предсказанный класс',ylabel='Истинный класс',title='Частые ошибки · число записей' if name=='frequent' else '999 классов · log(1 + число записей)')
        fig.tight_layout()
        fig.savefig(out/(name+'.png'),dpi=155 if name=='frequent' else 300)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='cnn01')
    summarize(replay(parser.parse_args().run))
