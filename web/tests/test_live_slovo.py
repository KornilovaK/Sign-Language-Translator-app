"""Validate live preprocessing and predictions against the offline training pipeline."""
import numpy as np
import torch
from experiments import compare_body_missing as offline
from demo.live_slovo import Predictor,ROOT

for _,filename,config in [('world','body-exp-world_full-37.pt','world_full'),('combined','body-exp-world_body_cnn_tuned-37.pt','world_body_cnn_tuned')]:
    predictor=Predictor(ROOT/'models'/filename,config)
    ck=torch.load(ROOT/'models'/filename,map_location='cpu',weights_only=True)
    training_net=offline.Model(130 if predictor.kind=='world' else 217,'cnn',0).eval();training_net.load_state_dict(ck['state_dict'])
    for r in offline.D['train'][:3]+offline.D['val'][:3]:
        with np.load(offline.DATA/'pose-features'/f'{r["id"]}.npz') as pose:
            shoulder=pose['shoulders'];visibility=pose['visibility']
        live=predictor.features(r['world'],r['image'],r['hand_mask'],shoulder,visibility,r['aspect'])
        reference=offline.make(r,predictor.kind,'full','zero')
        assert live.shape==reference.shape and np.allclose(live,reference,atol=3e-6), (config,r['id'],np.max(np.abs(live-reference)))
        x=torch.from_numpy(live[None]);length=torch.tensor([len(live)])
        with torch.no_grad():a=predictor.net(x);b=training_net(x,length)
        assert torch.allclose(a,b,atol=1e-5), (config,r['id'])
print('pass: both live models match offline features and logits on six clips')
