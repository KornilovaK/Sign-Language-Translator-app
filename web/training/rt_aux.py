"""Training-only paired losses for the E2 encoder. No extra inference inputs."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

CONFIG = {'RT7':(.3,0.), 'RT8':(0.,.2), 'RT9':(.3,.2)}
TEMPERATURE = 2.


class PairedLoss(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.cr,self.mr=CONFIG[arm]
        # Do not perturb classifier initialization or its dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.decode=nn.Linear(128,2*(42+63)) if self.mr else None

    def forward(self,model,x,lengths,rows):
        if self.mr:
            logits,h=model(x,lengths,return_sequence=True)
        else:
            logits=model(x,lengths)
        ids=[i for i,row in enumerate(rows) if '_clean' in row]
        losses={}
        if not ids:
            return logits,losses
        clean=pad_sequence([rows[i]['_clean'] for i in ids],batch_first=True).to(x.device)
        n=clean.shape[1]
        if self.cr:
            # Same network, no stochastic dropout and no gradient on the reference.
            was_training=model.training
            try:
                model.eval()
                with torch.no_grad():
                    target=model(clean,lengths[ids])
            finally:
                model.train(was_training)
            temp=TEMPERATURE
            losses['consistency']=F.kl_div(F.log_softmax(logits[ids]/temp,-1),
                F.softmax(target/temp,-1),reduction='batchmean')*temp**2
        if self.mr:
            hidden=clean[...,220:222].bool() & ~x[ids,:n,220:222].bool()
            pred=self.decode(h[ids,:n]).unflatten(-1,(2,105))
            for key,lo,hi,flag,out in [('body',126,210,222,pred[...,:42]),
                                        ('world',225,351,351,pred[...,42:])]:
                valid=hidden & clean[...,flag:flag+2].bool()
                truth=clean[...,lo:hi].unflatten(-1,(2,-1))
                # Mean over valid hand-frames; absent modalities contribute zero.
                error=F.smooth_l1_loss(out,truth,reduction='none').mean(-1)
                losses[key]=(error*valid).sum()/valid.sum().clamp_min(1)
        return logits,losses

    def penalty(self,losses):
        return self.cr*losses.get('consistency',0.) + .5*self.mr*(losses.get('body',0.)+losses.get('world',0.))
