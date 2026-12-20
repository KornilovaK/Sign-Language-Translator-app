"""Audit all exact labels, candidate name collisions, masks and source timing.

Textual similarity is not linguistic equivalence. Never merges labels or edits
metadata. All clip lists and identifiers remain local and ignored by Git.
"""
import collections,csv,difflib,json,re,unicodedata
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data/slovo-full-study';m=json.loads((D/'manifest.json').read_text(encoding='utf8'));rows=m['samples'];byid={x['video_id']:x for x in rows};labels=m['labels'];counts=collections.Counter(r['gloss'] for r in rows)
assert len(rows)==len(byid) and len(labels)==len(set(labels))

def normalized(s,replace_yo=False):
    s=unicodedata.normalize('NFKC',s).casefold()
    if replace_yo:s=s.replace('ё','е')
    return ' '.join(''.join(ch if ch.isalnum() else ' ' for ch in s).split())

def groups(yo):
    x=collections.defaultdict(list)
    for label in labels:x[normalized(label,yo)].append(label)
    return [v for v in x.values() if len(v)>1]

base=groups(False);folded=groups(True)
# Exhaustive character candidate generation over all pairs; threshold is a
# heuristic, not a claim that different words describe identical signs.
near=[]
for i,a in enumerate(labels):
    na=normalized(a,True)
    for b in labels[i+1:]:
        nb=normalized(b,True)
        if na==nb or min(len(na),len(nb))<4 or abs(len(na)-len(nb))>3 or na[:2]!=nb[:2]:continue
        score=difflib.SequenceMatcher(None,na,nb).ratio()
        if score>=.84:near.append((round(score,3),a,b))
near.sort(key=lambda x:(-x[0],x[1],x[2]))
summary=collections.Counter();nohand=[];low=[];pose_none=[];zero_in_seen=0;nonzero_in_missing=0;count=0;byclass=collections.Counter()
for f in sorted((D/'features').glob('*/*.npz')):
    with np.load(f,allow_pickle=False) as z:
        ids=z['video_id'].tolist();offsets=z['offsets'];masks=z['masks'];h0=z['h0'];h1=z['h1'];pose=z['pose']
        for i,id in enumerate(ids):
            r=byid[id];a,b=map(int,offsets[i:i+2]);mask=masks[a:b];length=b-a;count+=1
            hf=int(mask[:,:2].any(1).sum());pf=int(mask[:,2].sum());summary['frames']+=length;summary['frames_no_hand']+=length-hf;summary['frames_no_pose']+=length-pf
            hands=np.stack((h0[a:b],h1[a:b]),axis=1)
            zero_in_seen+=int(np.logical_and(mask[:,:2],~np.any(hands!=0,axis=(2,3))).sum())
            nonzero_in_missing+=int(np.logical_and(~mask[:,:2],np.any(hands!=0,axis=(2,3))).sum())
            data={'video_id':id,'label':r['gloss'],'partition':r['partition'],'source_file':r['source_file'],'frames':length,'hand_frames':hf,'pose_frames':pf,
                  'begin_frame':r['begin_frame'],'end_frame':r['end_frame'],'signer_id':r['signer_id']}
            if hf==0:nohand.append(data);byclass[r['gloss']]+=1
            elif hf/length<.25:low.append(data)
            if pf==0:pose_none.append(data)
    print('audit',count,'/',len(rows),flush=True) if count%3000==0 or count==len(rows) else None
assert count==len(rows)
# Identify source pairs using observed no-prefixed IDs without assuming content.
prefix=[]
for r in rows:
    id=r['video_id']
    if id.startswith('no') and id[2:] in byid:
        orig=byid[id[2:]];prefix.append({'no_id':id,'original_id':id[2:],'no_label':r['gloss'],'original_label':orig['gloss'],
            'same_signer':r['signer_id']==orig['signer_id'],'same_partition':r['partition']==orig['partition']})
diffs=collections.Counter(r['num_frames_extracted']-(r['end_frame']-r['begin_frame']) for r in rows)
report={'scope':{'samples':len(rows),'labels':len(labels),'files':len(list((D/'features').glob('*/*.npz')))},
 'name_normalization_groups':base,'name_yo_fold_groups':folded,'near_text_candidates':near,
 'clip_counts':{'no_hand':len(nohand),'under_25pct_hand_but_nonzero':len(low),'no_pose':len(pose_none),'nohand_by_label':dict(byclass)},
 'frames':dict(summary),'mask_anomalies':{'observed_but_zero':zero_in_seen,'missing_but_nonzero':nonzero_in_missing},
 'length_minus_end_minus_begin':dict(diffs),'no_prefixed_matching_ids':{'count':len(prefix),'same_signer':sum(x['same_signer'] for x in prefix),'same_partition':sum(x['same_partition'] for x in prefix),'labels':dict(collections.Counter(x['no_label'] for x in prefix))},
 'no_hand_clips':nohand,'low_hand_clips':low,'no_pose_clips':pose_none,'no_prefixed_pairs':prefix}
(D/'audit-full.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
with (D/'AUDIT_КЛАССОВ.md').open('w',encoding='utf8') as f:
 f.write('# Проверка названий классов Slovo\n\nАвтоматическая проверка всех названий, а не подтверждение равенства жестов. Никакие метки не объединены. Нормализация: Unicode NFKC, casefold и разбиение по пунктуации. Ё и Е отдельно рассмотрены второй проверкой. Для дактиля регистр может различать букву и слово.\n\n## Совпадение после нормализации регистра и пунктуации\n\n')
 for v in base:f.write('- '+' / '.join('`'+x+'` ('+str(counts[x])+')' for x in v)+'\n')
 f.write('\n## Дополнительные совпадения при замене ё → е\n\n')
 for v in folded:
  if v not in base:f.write('- '+' / '.join('`'+x+'` ('+str(counts[x])+')' for x in v)+'\n')
 f.write('\n## Похожие названия — кандидаты, не автоматические дубли\n\nДалее сравнение строк с ограничениями, поэтому это не полная проверка семантических дублей и их нельзя объединять без проверки роликов и смысла.\n\n| Метка 1 | Метка 2 | Сходство строк |\n|---|---|---:|\n')
 for score,a,b in near:f.write(f'| {a.replace("|",chr(92)+"|")} | {b.replace("|",chr(92)+"|")} | {score:.3f} |\n')
with (D/'РОЛИКИ_БЕЗ_РУК.md').open('w',encoding='utf8') as f:
 f.write('# Записи, где детектор не обнаружил руки ни на одном кадре\n\nРазметка источника не доказывает, что руки в кадре отсутствовали; требуется смотреть видео. `no_event` показан отдельно.\n\n| Метка | Количество |\n|---|---:|\n')
 for label,n in sorted(byclass.items(),key=lambda x:(-x[1],x[0])):f.write(f'| {label.replace("|",chr(92)+"|")} | {n} |\n')
 f.write('\nСписок ID, долей и метаданных сохранён в audit-full.json.\n')
print('EXACT_GROUPS',base,'YO_GROUPS',folded,'NEAR',len(near),'NO_HAND',len(nohand),'LOW_HAND',len(low),'NO_POSE',len(pose_none),'MASK',zero_in_seen,nonzero_in_missing,'NO_PREFIX_PAIRS',len(prefix),'same signer',sum(x['same_signer'] for x in prefix),'same split',sum(x['same_partition'] for x in prefix),'DIFFS',diffs.most_common(8),flush=True)
print('NOHAND_CLASS_COUNTS',byclass,flush=True)
