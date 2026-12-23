"""Offline contact sheets with searchable E and followup predictions."""
from analysis.e_common import OUT
import json,html

def build():
    rows=json.loads((OUT/'followup.json').read_bytes())
    assert len(rows)==486
    page=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Slovo · 486 ошибок</title>
<style>body{max-width:1080px;margin:24px auto;padding:0 14px;background:#f6f8f4;color:#19322e;font:16px/1.5 system-ui}
header{position:sticky;top:0;background:#f6f8f4;padding:12px 0;border-bottom:2px solid}
button,input,select{padding:8px;margin:4px} article{padding:12px 0;border-bottom:1px solid #a9c4ae}img{width:100%;max-height:260px;object-fit:contain;object-position:left}small{color:#456}
</style><h1>Slovo · 486 общих ошибок</h1><p>Семь кадров на клип. Порядок исходных прогнозов от E0 до E6. Фильтры пересекаются. Группа Logos не доказывает тождество жестов.</p>
<header><input placeholder="Слово, ID, прогноз" oninput="filterRows()" id="query">
<select id="kind" onchange="filterRows()"><option value="">Все</option><option value="persistent">Все 12 ошиблись</option><option value="recover">Повтор помог</option><option value="miss">Кистей нет ≥ 50%</option><option value="repair">Затрагивает HT</option><option value="group">≥ 4 в группе Logos</option><option value="far">Ни одного Top-5</option></select>
<strong id="total"></strong></header>''']
    for r in sorted(rows,key=lambda r:(r['recovered'], -r['absent'])):
        assert (OUT/(r['id']+'.jpg')).exists()
        tags=['persistent' if not r['recovered'] else 'recover']
        if r['absent']>=.5:tags.append('miss')
        if r['h']:tags.append('repair')
        if r['related']>=4:tags.append('group')
        if not r['top5']:tags.append('far')
        page.append(f"""<article class="{' '.join(tags)}"><b>{html.escape(r['label'])}</b> · ID {r['signer']} · {r['id']}
        <br>Верный ответ в Top-5 у {r['top5']}/7 · Успешные повторы {r['recovered']}/5 · Нет обеих кистей {r['absent']:.0%} · HT {r['h']} кисть-кадров
        <br><img loading="lazy" src="{r['id']}.jpg" alt="Кадры"><br>{html.escape(' · '.join(r['predictions']))}
        <details><summary>Повторы и диагностика</summary><small>{html.escape(str(r['repeat']))}<br>Флаг перестановки в {r['swap']} кадрах. В группе цели Logos {r['related']}/7. Ранг цели у ансамбля {r['rank']}.</small></details></article>""")
    page.append('''<script>function filterRows(){let n=0;const q=document.getElementById("query").value.toLowerCase(),k=document.getElementById("kind").value;
    for(const a of document.querySelectorAll("article")){a.hidden=!(a.textContent.toLowerCase().includes(q)&&(!k||a.classList.contains(k)));if(!a.hidden)n++}
    document.getElementById("total").textContent=n+" из 486"}filterRows()</script></html>''')
    (OUT/'index.html').write_text('\n'.join(page),encoding='utf-8')

if __name__=='__main__':build()
