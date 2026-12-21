"""Local review gallery. Do not redistribute frames."""
from analysis.mirror_scan import ROOT
from pathlib import Path
import json,html
import cv2,numpy as np

def make():
 pairs=json.loads((ROOT/'pairs.json').read_text())
 anchors=json.loads((ROOT/'anchors.json').read_text()) if (ROOT/'anchors.json').exists() else {}
 records=[json.loads(x) for x in (ROOT/'all-hands.jsonl').read_text().splitlines()]
 def pic(u,label):
  return f'<figure><img loading="lazy" src="frames/{u}.jpg"><figcaption>{u[:8]} · {label}</figcaption></figure>'
 page=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>SignScope · Ориентация</title>
 <style>body{font:16px system-ui;color:#16323c;background:#f2f5f5;margin:4%}main{max-width:1080px;margin:auto}figure{display:inline-block;margin:5px}img{width:222px;height:260px;object-fit:contain;background:#122e37}article{display:inline-block;background:white;padding:10px;margin:5px;border-radius:12px}a{color:#096354}h2{margin-top:36px}figcaption{font:14px monospace;padding:6px 0}</style><main>
 <h1>SignScope · Проверка ориентации</h1><a href="#pairs">Сходство фона</a>　<a href="#text">Надписи</a>　<a href="#errors">Ошибки коррекции</a>
 <h2 id="pairs">Кандидаты на относительное отражение</h2><p>Показаны исходные кадры. Сравните расположение предметов. Совпадение деталей после отражения не определяет, какой из двух кадров зеркальный.</p>''']
 for a,b,n,f,*_ in pairs:
  page.append('<article>'+pic(a,'A')+pic(b,'Б')+f'<br>Совпадения после отражения {n} · без него {f}</article>')
 page.append('<h2 id="text">Ориентиры по надписям</h2><p>Ручная оценка первого кадра. Возможны стилизованные или изначально зеркальные принты.</p>')
 for u,label in anchors.items():page.append(pic(u,'зеркально' if label=='reflected' else 'прямо'))
 page.append('<h2 id="errors">Увеличилось число переключений · train</h2><p>Для воспроизведения запустите SignScope на порту 8767.</p>')
 for r in records:
  if r['train'] and len(r['after'])>len(r['before']):
   u=r['uid'];frame=next((i for i in r['after'] if i not in r['before']),r['after'][0])
   page.append(f'<p><a href="http://127.0.0.1:8767/?clip={u}&frame={frame}">{u[:8]} · кадр {frame}</a> · {len(r["before"])} → {len(r["after"])}</p>')
 (ROOT/'index.html').write_text(''.join(page)+'</main></html>',encoding='utf8')
if __name__=='__main__':make()
