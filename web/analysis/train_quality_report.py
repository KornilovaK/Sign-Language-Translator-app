"""Generate a local, deduplicated review queue without changing training data."""
from collections import Counter,defaultdict
import json
from analysis.audit_train_quality import OUT,FLAGS

def priority(r):
    f=set(r['flags'])
    if r['label']=='no_event':return 'background'
    if f-{'swap','finger'}:return 'check_video'
    if r['supported_swaps']:return 'track'
    if f:return 'review'
    return 'unflagged'

def main():
    rows=json.loads((OUT/'clips.json').read_bytes())
    for r in rows:r['priority']=priority(r)
    signs=[r for r in rows if r['priority']!='background']
    queue=sorted([r for r in signs if r['flags']],key=lambda r:(r['priority']!='check_video',r['priority']!='track',-len(r['flags']),-len(r['supported_swaps']),r['video_id']))
    (OUT/'queue.json').write_text(json.dumps(queue,ensure_ascii=False,indent=1),encoding='utf8')
    print(Counter(r['priority'] for r in rows),len(set(r['video_id'] for r in queue)))
    print('local',Counter(r['priority'] for r in queue if r['local_video']))
    lines=['# Slovo · контроль качества train v2','',
           'Сигналы для проверки по оригиналам. Данные и разбиение сохранены. Один клип попадает в одну очередь.','']
    lines+=['| Очередь | Клипов |','|---|---:|']+[f'| {k} | {v} |' for k,v in Counter(r['priority'] for r in rows).items()]
    lines+=['','check_video — пропуски, низкое покрытие, расхождение с позой или стороной. track — вероятный переход одной кисти между слотами с поддержкой Pose. review — оставшиеся скачки и переключения. background — отдельный анализ no_event. unflagged — сигналы не обнаружены.','',
            'empty — нет рук. sparse — руки видны менее чем в четверти кадров. active — поднятое запястье без соответствующей кисти. side — устойчивое несовпадение слота. swap — возможное переключение. pose — далеко от обоих запястий. finger — краткий скачок точки при стабильной ладони.','']
    for key in ['signer','label']:
        groups=defaultdict(list)
        for r in signs:groups[r[key]].append(r)
        summary=[]
        for k,g in groups.items():
            c=Counter(f for r in g for f in r['flags'])
            n=len(g);a=sum(r['priority']=='check_video' for r in g)
            summary.append((a/n,k,n,a,sum(bool(r['flags']) for r in g),sum(bool(r['supported_swaps']) for r in g),*[c[f] for f in FLAGS]))
        lines+=['## '+key,'','| ID / класс | Всего | Видео | Видео % | Сигнал | Смена с Pose | '+' | '.join(FLAGS)+' |','|---|'+'---:|'*(5+len(FLAGS))]
        for rate,k,n,a,*v in sorted(summary,reverse=True):
            lines.append('| '+' | '.join(map(str,[k,n,a,round(100*rate,1),*v]))+' |')
        lines.append('')
        print(key,'top supported',sorted([(round(s[5]/s[2],3),s[1][:12],s[5],s[2]) for s in summary if s[2]>=(100 if key=='signer' else 12)],reverse=True)[:5])
        print('top count',sorted([(s[5],s[1][:12],s[2]) for s in summary],reverse=True)[:4])
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
