"""Build an offline, private comparison gallery using locally extracted previews."""
import html,json
import numpy as np
from analysis.hard160 import CACHE,cases,methods,OUT

def main():
    pool=json.loads((CACHE/'peers.json').read_bytes())
    replay=CACHE/'replay.json'
    results={r['id']:r for r in json.loads(replay.read_bytes())} if replay.exists() else {}
    items={r['id']:r for r in cases}
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Slovo · 160 сравнений</title>
<style>body{font:16px/1.5 system-ui;color:#183832;background:#f7f8f4;margin:auto;max-width:1060px;padding:0 16px}
header{position:sticky;top:0;background:#f7f8f4;border-bottom:2px solid;padding:12px 0}
input,select{padding:8px;margin-right:8px}article{border-bottom:1px solid #afc3bd;padding:14px 0}img{display:block;width:100%;object-fit:contain;max-height:235px;object-position:left}small{color:#385854}h2{margin:0}
</style><h1>Slovo · 160 сложных записей</h1><p>Вверху ошибка на валидации, ниже другой исполнитель из train. Семь кадров распределены по длительности каждого ролика. Моменты жеста могут не совпадать. Один пример на исполнителя. Для показа выбран близкий к медианам длительности и видимости. Это не эталон РЖЯ.</p>
<header><input id="q" placeholder="Слово или ID" oninput="update()"><select id="filter" onchange="update()"><option value="">Все</option><option value="loss">Пустых кадров больше на &gt;20 п.п.</option><option value="two">Две кисти реже на &gt;20 п.п.</option><option value="full">Нет пустых кадров</option><option value="rank">Улучшение ранга после согласования</option><option value="bg">Фон</option></select><b id="n"></b></header>''']
    for r in sorted(pool,key=lambda r:r['median'][0]-r['sample'][0]):
        key=r['id']
        a,b=r['sample'],r['median']
        tags=[]
        if a[0]-b[0]>.2:tags.append('loss')
        if b[1]-a[1]>.2:tags.append('two')
        if a[0]==0:tags.append('full')
        if r['label']=='no_event':tags.append('bg')
        note=''
        if key in results:
            w=results[key]
            if w['ranks'][-1]<w['ranks'][0]:tags.append('rank')
            note=f"<p>E2 · исходный ранг {w['ranks'][0]} · {html.escape(w['top'][0])}</p>"
            note+='<details><summary>Повторная детекция · кадры и ранг цели</summary>'
            for k,name in enumerate(['Исходное изображение','Гамма','CLAHE','Область кистей','Согласование']):
                note+=f"<div>{name} · {w['accepted'][k]} из {w['empty']} · ранг {w['ranks'][k+1]} · {html.escape(w['top'][k+1])}</div>"
            note+='</details>'
        parts.append(f'''<article class="{' '.join(tags)}"><h2>{html.escape(r['label'])}</h2>
        <small>{key} · {r['signer']} · нет обеих кистей {a[0]:.1%} · видны две {a[1]:.1%}</small>
        <img loading="lazy" src="../{key}.jpg" alt="Валидация">
        <small>{r['reference']} · {r['ref_signer']} · train</small>
        <img loading="lazy" src="{r['reference']}.jpg" alt="Сравнение">
        Медианы по {len(r['peers'])} другим ID · нет обеих кистей {b[0]:.1%} · видны две {b[1]:.1%}
        {note}</article>''')
    parts.append('''<script>function update(){let n=0;let k=document.querySelector('#filter').value,q=document.querySelector('#q').value.toLowerCase();for(const el of document.querySelectorAll('article')){el.hidden=!(el.textContent.toLowerCase().includes(q)&&(!k||el.classList.contains(k)));if(!el.hidden)n++}document.querySelector('#n').textContent=n+' из 160'}update()</script></html>''')
    (CACHE/'index.html').write_text('\n'.join(parts),encoding='utf8')

if __name__=='__main__':main()
