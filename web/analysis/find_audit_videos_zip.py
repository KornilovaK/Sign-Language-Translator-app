"""List two published Slovo zip central directories via HTTP range; select labels.

This does not claim full dataset availability or permission to redistribute.
"""
import io,json,zipfile,collections
from pathlib import Path
from urllib.request import Request,urlopen
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data/slovo-full-study';m=json.loads((D/'manifest.json').read_text(encoding='utf8'))
wanted={'веселый','весёлый','желтый','жёлтый','Я','я'};ids={r['video_id']:r['gloss'] for r in m['samples'] if r['gloss'] in wanted};base='https://huggingface.co/datasets/34data/slovo/resolve/c45cbe040e4983220f8d1fd290091859caa9392b/'
class Remote(io.RawIOBase):
 def __init__(self,url,size):self.url=url;self.size=size;self.p=0
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.p
 def seek(self,off,whence=0):
  self.p=off if whence==0 else self.p+off if whence==1 else self.size+off
  return self.p
 def read(self,n=-1):
  if n<0:n=self.size-self.p
  if n<=0 or self.p>=self.size:return b''
  a=self.p;b=min(self.size-1,a+n-1)
  with urlopen(Request(self.url,headers={'Range':f'bytes={a}-{b}','User-Agent':'Mozilla/5.0'}),timeout=45) as r:
   if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {a}-{b}/'):raise ValueError('range unsupported')
   data=r.read()
  if len(data)!=b-a+1:raise ValueError('short response')
  self.p+=len(data);return data
found=[]
for name,size in [('data_001.zip',410147133),('data_002.zip',410766214)]:
 with zipfile.ZipFile(Remote(base+name,size)) as z:
  items=z.infolist();print(name,'files',len(items),flush=True)
  for x in items:
   key=Path(x.filename).stem
   if key in ids:found.append({'zip':name,'entry':x.filename,'video_id':key,'label':ids[key],'bytes':x.file_size})
print('found',json.dumps(found,ensure_ascii=False),flush=True)
(D/'audit-videos/zip-candidates.json').write_text(json.dumps(found,ensure_ascii=False,indent=2),encoding='utf8')
