"""Train from scratch on full Slovo hand/pose coordinates, signer-disjoint.

Uses all frames, train-only clip-consistent augmentations; fixed validation only.
Separate test partition is not used for optimizer, statistics or model selection.
Downloads/weights remain local. Checkpoint each epoch for reproducibility/resume.
"""
import argparse,copy,hashlib,json,random,time
from collections import Counter
from pathlib import Path
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from full_slovo_features import coherent_augment,build_features,standardize,NUM_CONT,N_INPUT

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data/slovo-full-study';FEAT=DATA/'features';DEST=ROOT/'models';

def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(1<<20):h.update(b)
 return h.hexdigest()

def load_data(manifest,smoke=False):
    rows={r['video_id']:r for r in manifest['samples'] if r['partition'] in ('train','val')}
    need={r['source_file'] for r in rows.values()};features=[]
    for f in manifest['files']:
        if f['path'] not in need:continue
        p=FEAT/f['path'].split('/')[1]/(Path(f['path']).stem+'.npz')
        if not p.exists():
            if smoke:continue
            raise FileNotFoundError('Incomplete feature dataset: '+str(p))
        features.append((f,p))
    if not features:raise ValueError('No local feature files')
    by={s:[] for s in ('train','val')};seen=set()
    for n,(src,path) in enumerate(features,1):
        with np.load(path,allow_pickle=False) as z:
            ids=z['video_id'];offsets=z['offsets'];h0=z['h0'];h1=z['h1'];p=z['pose'];m=z['masks'];width=z['width'];height=z['height']
            if len(offsets)!=len(ids)+1 or offsets[0]!=0 or offsets[-1]!=len(h0) or len(h0)!=len(h1) or len(h0)!=len(p) or len(h0)!=len(m):raise ValueError('invalid arrays '+str(path))
            for j,vid in enumerate(ids.tolist()):
                r=rows.get(vid)
                if r is None:continue
                if vid in seen:raise ValueError('duplicate sample '+vid)
                if src['path']!=r['source_file']:raise ValueError('wrong source file')
                a,b=int(offsets[j]),int(offsets[j+1]);nframes=b-a
                if nframes!=r['num_frames_extracted'] or nframes<5:raise ValueError('unexpected number of frames '+vid)
                hands=np.stack((h0[a:b],h1[a:b]),axis=1)
                by[r['partition']].append({'h':hands,'p':p[a:b].copy(),'m':m[a:b].copy(),'w':int(width[j]),'height':int(height[j]),
                    'target':int(r['target_id']),'signer':r['signer_id'],'id':vid});seen.add(vid)
        if n%10==0 or n==len(features):print('read shards',n,'/',len(features),'train',len(by['train']),'val',len(by['val']),flush=True)
        if smoke and len(by['train'])>=300:break
    if not smoke and seen!=set(rows):raise ValueError(f'missing train/val samples {len(set(rows)-seen)}')
    if not by['train'] or not by['val']:raise ValueError('empty train or val; smoke needs enough loaded shards')
    assert not ({r['signer'] for r in by['train']}&{r['signer'] for r in by['val']})
    return by

def feature_stats(rows):
    total=np.zeros(NUM_CONT,np.float64);square=np.zeros(NUM_CONT,np.float64);count=np.zeros(NUM_CONT,np.int64)
    for r in rows:
        x,v=build_features(r['h'],r['p'],r['m'],r['w'],r['height']);a=x[:,:NUM_CONT].astype(np.float64)
        total+=(a*v).sum(0);square+=(a*a*v).sum(0);count+=v.sum(0)
    if (count==0).any():raise ValueError('Some feature columns never observed in train')
    mean=total/count;var=np.maximum(square/count-mean**2,0);std=np.maximum(np.sqrt(var),1e-3)
    return mean.astype(np.float32),std.astype(np.float32)

class Net(nn.Module):
    def __init__(self,classes):
        super().__init__();self.c1=nn.Conv1d(N_INPUT,96,3,padding=1);self.c2=nn.Conv1d(96,96,3,padding=1);self.drop=nn.Dropout(.3)
        self.head=nn.Sequential(nn.Linear(96*8,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,classes))
    def forward(self,x,lengths):
        valid=(torch.arange(x.shape[1],device=x.device)[None,None,:]<lengths[:,None,None]).to(x.dtype)
        z=F.relu(self.c1(x.transpose(1,2)))*valid;z=self.drop(F.relu(self.c2(z))*valid);parts=[]
        for i,n in enumerate(lengths.tolist()):parts.append(F.adaptive_avg_pool1d(z[i:i+1,:,:n],8))
        return self.head(torch.cat(parts).flatten(1))

def batch(rows,mean,std,rng=None):
    x=[];y=[];aug=Counter()
    for r in rows:
        h,p,m=r['h'],r['p'],r['m']
        if rng is not None:
            h,p,m,info=coherent_augment(h,p,m,rng);aug['affine_applied']+=int(info['affine_applied']);aug['temporal_applied']+=int(info['speed']!=1.)
        z,v=build_features(h,p,m,r['w'],r['height']);x.append(standardize(z,v,mean,std));y.append(r['target'])
    lengths=torch.tensor([len(z) for z in x],dtype=torch.long);out=torch.zeros((len(x),int(lengths.max()),N_INPUT),dtype=torch.float32)
    for j,z in enumerate(x):out[j,:len(z)]=torch.from_numpy(z)
    return out,lengths,torch.tensor(y,dtype=torch.long),aug

def evaluate(model,rows,mean,std,batch_size,nlabels):
    model.eval();correct=top5=total=0;perclass=np.zeros((nlabels,2),dtype=np.int64);signers={};loss=0.
    with torch.no_grad():
        for start in range(0,len(rows),batch_size):
            r=rows[start:start+batch_size];x,l,y,_=batch(r,mean,std);logits=model(x,l);guess=logits.argmax(1);n=len(y)
            loss+=float(F.cross_entropy(logits,y,reduction='sum'));good=guess.eq(y);correct+=int(good.sum());top5+=int((logits.topk(min(5,nlabels),1).indices==y[:,None]).any(1).sum());total+=n
            for j,example in enumerate(r):
                k=example['target'];perclass[k,1]+=1;perclass[k,0]+=int(good[j]);g=signers.setdefault(example['signer'],[0,0]);g[0]+=int(good[j]);g[1]+=1
    valid=perclass[:,1]>0;recall=np.divide(perclass[valid,0],perclass[valid,1]);return {'count':total,'correct':correct,'accuracy':correct/total,'top5_accuracy':top5/total,
        'mean_loss':loss/total,'macro_recall_present_classes':float(recall.mean()),'classes_present':int(valid.sum()),'classes_total':nlabels,
        'signers':len(signers),'mean_signer_accuracy':float(np.mean([a/b for a,b in signers.values()]))}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=20);parser.add_argument('--batch-size',type=int,default=32);parser.add_argument('--seed',type=int,default=20261219);parser.add_argument('--threads',type=int,default=2);parser.add_argument('--no-augment',action='store_true');parser.add_argument('--resume',action='store_true');parser.add_argument('--smoke',action='store_true');parser.add_argument('--warmup',action='store_true');parser.add_argument('--init-warmup',action='store_true');a=parser.parse_args()
    if not (1<=a.epochs<=200 and 1<=a.batch_size<=128 and 1<=a.threads<=8):parser.error('invalid training settings')
    if sum((a.smoke,a.warmup,a.init_warmup))>1 and not (a.init_warmup and a.resume and not a.smoke and not a.warmup):parser.error('incompatible training modes')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);random.seed(a.seed)
    manifest_path=DATA/'manifest.json';manifest=json.loads(manifest_path.read_text(encoding='utf8'));parts=load_data(manifest,smoke=a.smoke or a.warmup)
    mean,std=feature_stats(parts['train']);labels=manifest['labels'];model=Net(len(labels));opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    # Mild inverse-square-root weighting avoids the 400 no_event clips dominating.
    counts=np.bincount([r['target_id'] for r in manifest['samples'] if r['partition']=='train'],minlength=len(labels));weights=1/np.sqrt(np.maximum(counts,1));weights/=weights[counts>0].mean();criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    if a.smoke:
        x,l,y,aug=batch(parts['train'][:min(a.batch_size,len(parts['train']))],mean,std,rng);model.train();loss=criterion(model(x,l),y)
        if not torch.isfinite(loss):raise ValueError('nonfinite smoke loss')
        loss.backward();opt.step();print('SMOKE PASSED: loss',round(float(loss),4),'batch',len(y),'labels',len(labels),'aug',dict(aug),flush=True);return
    tag='augmented' if not a.no_augment else 'baseline';checkpoint=DEST/f'full-slovo-{tag}-last.pt';bestfile=DEST/f'full-slovo-{tag}-best.pt';record=DATA/f'training-{tag}.json';manifest_hash=sha256(manifest_path)
    warmfile=DEST/'full-slovo-augmented-warmup.pt'
    if a.warmup:
        if a.no_augment or a.resume:raise ValueError('Warm-up uses the augmented training subset only')
        model.train();order=rng.permutation(len(parts['train']));total=0;loss_sum=0.;augs=Counter();start=time.monotonic()
        for i in range(0,len(order),a.batch_size):
            sample=[parts['train'][j] for j in order[i:i+a.batch_size]];x,length,y,info=batch(sample,mean,std,rng);augs.update(info)
            opt.zero_grad();loss=criterion(model(x,length),y)
            if not torch.isfinite(loss):raise ValueError('nonfinite warm-up loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();loss_sum+=float(loss)*len(y);total+=len(y)
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'mean':torch.from_numpy(mean),'std':torch.from_numpy(std),
               'manifest_sha256':manifest_hash,'labels':labels,'seed':a.seed,'batch_size':a.batch_size,'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
               'train_samples':total,'unique_signers':len({r['signer'] for r in parts['train']}),'sample_ids':[r['id'] for r in parts['train']],
               'train_loss':loss_sum/total,'augmentations':dict(augs),'elapsed_seconds':round(time.monotonic()-start,1),'deployment_ready':False}
        temp=warmfile.with_suffix('.partial.pt');torch.save(state,temp);temp.replace(warmfile)
        print('WARMUP COMPLETED: train examples',total,'signers',state['unique_signers'],'training loss',round(state['train_loss'],4),'seconds',state['elapsed_seconds'],'no validation or test evaluated',flush=True);return
    best=float('inf');wait=0;start_epoch=1;history=[]
    if a.init_warmup and not a.resume:
        saved=torch.load(warmfile,map_location='cpu',weights_only=True)
        if saved['manifest_sha256']!=manifest_hash or saved['seed']!=a.seed or saved['batch_size']!=a.batch_size or a.no_augment:raise ValueError('Warm-up settings or manifest do not match')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);mean=saved['mean'].numpy();std=saved['std'].numpy();rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'])
        print('Continuing from one training-only warm-up pass; normalization fitted on',saved['train_samples'],'initial training examples',flush=True)
    if a.resume:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['manifest_sha256']!=manifest_hash or saved['augment']!= (not a.no_augment) or saved['batch_size']!=a.batch_size or saved['seed']!=a.seed:raise ValueError('Resume settings or manifest do not match')
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);mean=saved['mean'].numpy();std=saved['std'].numpy();rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng']);best=saved['best_loss'];wait=saved['wait'];start_epoch=saved['epoch']+1;history=saved['history']
    start=time.monotonic();print('START',tag,'train',len(parts['train']),'val',len(parts['val']),'classes',len(labels),'batch',a.batch_size,'threads',a.threads,flush=True)
    for epoch in range(start_epoch,a.epochs+1):
        model.train();order=rng.permutation(len(parts['train']));total=loss_sum=0;augs=Counter();epoch_start=time.monotonic()
        for i in range(0,len(order),a.batch_size):
            samples=[parts['train'][j] for j in order[i:i+a.batch_size]];x,length,y,counts_aug=batch(samples,mean,std,None if a.no_augment else rng);augs.update(counts_aug)
            opt.zero_grad();loss=criterion(model(x,length),y)
            if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();loss_sum+=float(loss)*len(y);total+=len(y)
        val=evaluate(model,parts['val'],mean,std,a.batch_size,len(labels));improved=val['mean_loss']<best-1e-5
        if improved:best=val['mean_loss'];wait=0
        else:wait+=1
        row={'epoch':epoch,'train_loss':loss_sum/total,'val':val,'seconds':round(time.monotonic()-epoch_start,1),'augmentations':dict(augs)};history.append(row)
        state={'epoch':epoch,'model':model.state_dict(),'optimizer':opt.state_dict(),'labels':labels,'mean':torch.from_numpy(mean),'std':torch.from_numpy(std),
          'manifest_sha256':manifest_hash,'augment':not a.no_augment,'seed':a.seed,'batch_size':a.batch_size,'best_loss':best,'wait':wait,'history':history,
          'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'deployment_ready':False,
          'source':'Slovo normalized image coordinates; no mirroring; hand slot identity not independently guaranteed'}
        temp=checkpoint.with_suffix('.partial.pt');torch.save(state,temp);temp.replace(checkpoint)
        if improved:
            temp=bestfile.with_suffix('.partial.pt');torch.save(state,temp);temp.replace(bestfile)
        record.write_text(json.dumps({'manifest_sha256':manifest_hash,'settings':vars(a),'history':history,'elapsed_seconds':round(time.monotonic()-start,1)},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        print('epoch',epoch,'train',round(row['train_loss'],4),'val',f"{val['correct']}/{val['count']}",'top5',round(val['top5_accuracy'],4),'macro-recall',round(val['macro_recall_present_classes'],4),'seconds',row['seconds'],'aug',dict(augs),flush=True)
        if wait>=5:print('early stopping',flush=True);break
    print('Training finished. Test has not been evaluated; independent validation of glosses and participants remains necessary.',flush=True)
if __name__=='__main__':main()
