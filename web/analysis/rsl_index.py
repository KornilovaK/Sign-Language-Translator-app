"""Cross-reference Slovo labels with public teaching indexes and local motion proxies."""
from urllib.parse import quote
import csv,json,re,sys,html
from collections import defaultdict,Counter
from pathlib import Path
from analysis.mirror_scan import ROOT,DATA

def norm(s):
 return s.strip().strip('!?.,').casefold()
def run(folder):
 source=lambda name:(folder/name).read_text(encoding='utf8')
 index=defaultdict(list)
 for title,slug,group in re.findall('"title":"([^"]+)","slug":"([^"]+)","nameCategory":"([^"]+)"',source('sfa').replace('\\"','"')):
  if not re.fullmatch('[a-zA-Z0-9_-]+',slug):continue
  index[(norm(title),group=='Алфавит')].append((title,slug))
 vog={}
 for vid,block in re.findall(r'watch\?v=([\w-]+)\s*</div></figure><p>(.*?)</p>',html.unescape(source('voginfo.ru.html')),re.S):
  for v in re.split('<br[^>]*>',block)[1:]:
   word=norm(re.sub('<[^>]*>','',v))
   if word:vog[word]=vid
 abc='АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЬЫЪЭЮЯ'
 times=dict(zip(abc,[8,14,20,25,30,37,43,49,55,61,67,73,78,84,90,97,103,108,114,119,125,132,137,142,148,153,159,165,171,175,181,187,193]))
 nums=dict(zip('один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать тридцать сорок шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот тысяча'.split(),[8,12,17,22,27,32,38,43,49,55,61,67,73,79,86,122,135,145,162,169,175,180,190,195,201,207,213,222,227,232,237,242,247,252,257,263]))
 nums.update({'две тысячи':268,'три тысячи':275,'четыре тысячи':280,'пять тысяч':287,'шесть тысяч':320})
 multi=dict(zip('одиннадцать двенадцать тринадцать четырнадцать пятнадцать'.split(),[94,100,105,111,116]))
 rules={}
 for desc,words in [('Одна ведущая','собака кошка мама бабушка мальчик солнце знать кушать учиться'),('Две симметричные','дом мир стол народ книга парк бежать кричать готовить спать'),('Две с разными ролями','понимать нервничать флаг выступать банк')]:
  for w in words.split():rules[w]=(desc,'https://vvrukax.ru/info/current-opening')
 for w in ['помогать','делать','математика','москва','подожди','терпеть']:
  rules[w]=('Две руки' if w in ['помогать','делать','математика'] else 'Одна рука','https://mmc.vega-int.ru/uploads/docs/2018/8-1_uchpos_dlya_perevodchikov_rzhya.pdf#page=45')
 rules['да']=('Вариант одной рукой. Указательный и средний пальцы сгибаются к остальным. Сторона не указана.','https://storage.yandexcloud.net/dobro-static/prod/docs/844a4f0e-b3c4-7603-97bb-63885291b6a0/РТ_Регион93_2021%20Объединение.pdf#page=87')
 groups=['АЕЁСВ','ОРНШЩ','КЫИЙУ','ЗДЦЯБ','ГПЛМТ','ЧЖФЮ','ХЭЬЪ']
 hands={r['uid']:r for r in map(json.loads,(ROOT/'all-hands-v2.jsonl').open())}
 clips=defaultdict(list)
 for r in csv.DictReader(open(DATA/'author_annotations.csv'),delimiter='\t'):
  if r['text']!='no_event':clips[r['text']].append(r['attachment_id'])
 train={u for u,r in hands.items() if r['train']}
 rows=[]
 for label,us in sorted(clips.items()):
  w=norm(label);letter=label in times;links=[];found=index.get((w,letter),[])
  status='Название' if found else 'Нет совпадения'
  if not found and ';' in w:
   found=[entry for word in w.split(';') for entry in index.get((norm(word),False),[])]
   if found:status='Часть метки'
  if not found and w not in ('всё','все','е','ё'):
   found=[entry for (word,abc_flag),ls in index.items() if not abc_flag and word.replace('ё','е')==w.replace('ё','е') for entry in ls]
   if found:status='Проверить е/ё'
  for name,slug in found:links.append((name,'https://signflow.ru/'+slug))
  def yt(vid,t=0):return 'https://www.youtube.com/watch?v='+vid+('&t='+str(t)+'s' if t else '')
  extra=folder/'extra'/quote(label,safe='')
  if extra.is_file():
   result=extra.read_text()
   hit=re.search(r'<h2>\s*<span class="flag-icon flag-icon-ru bordered"></span>\s*([^<]+)</?[^>]*>.*?<video[^>]+src="https://media.spreadthesign.com/video/mp4/12/',result,re.S)
   if hit and norm(html.unescape(hit[1]))==w:
    links.append(('SpreadTheSign','https://spreadthesign.com/ru.ru/search/?q='+extra.name))
    status='Название в SpreadTheSign'
  if letter:links.extend([('ВОГ','https://voginfo.ru/zhestovyj-jazyk/obuchajushhie-videomaterialy/'),('Буква',yt('jtbwEalS0CE',times[label]))])
  elif w in vog:links.append(('ВОГ','https://voginfo.ru/zhestovyj-jazyk/obuchajushhie-videomaterialy/'))
  if w in nums:links.append(('Число',yt('l4VmBNIVpfE',nums[w])))
  if w in multi:links.append(('Вариант',yt('l4VmBNIVpfE',multi[w])))
  rule,url=rules.get(w,('','')) if not letter else ('Дактиль, группа '+str(next(i+1 for i,g in enumerate(groups) if label in g))+' по Гейльману','https://signlang.ru/studyrsl/daktil/method/')
  if url:links.append(('Описание',url))
  if w in multi:rule='Два фрагмента урока. Сверить число рук.'
  if w=='да':links.append(('Dactylus','https://dactylus.ru/dictionary/text/da/'))
  uu=[u for u in us if u in train];sides=Counter(hands[u]['side'] for u in uu)
  ids=[next((u for u in uu if hands[u]['side']==k),None) for k in (0,1,-1)]
  rows.append(dict(label=label,kind='буква' if letter else 'слово / выражение',status=status,links=links,rule=rule,side_rule='не установлено',train=len(uu),H0=sides[0],H1=sides[1],unclear=sides[-1],swaps=sum(bool(hands[u]['before']) for u in uu),examples=[u for u in ids if u]))
 assert len(rows)==1000
 (ROOT/'lexicon.json').write_text(json.dumps(rows,ensure_ascii=False))
 print(Counter(r['status'] for r in rows),sum(bool(r['links']) for r in rows),sum(bool(r['rule']) for r in rows),sum(any(k=='ВОГ' for k,v in r['links']) for r in rows),sum(any(k=='Описание' for k,v in r['links']) for r in rows))
 print([r['label'] for r in rows if r['rule'] and r['kind']!='буква'])
if __name__=='__main__':run(Path(sys.argv[1]))
