"""Experimental temporal backbones for the D inputs. Not part of the frozen D queue."""
import math
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from architectures.slovo_models import TCN
from architectures.temporal_pool import temporal_pool
from training.series_d import WorldInput
from training.variants import Geometry


class Recurrent(TCN):
    def __init__(self,classes):
        super().__init__(classes)
        del self.blocks
        self.rnn = nn.GRU(128,64,num_layers=2,dropout=.2,batch_first=True,bidirectional=True)

    def forward(self,x,lengths):
        seq = pack_padded_sequence(self.input(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
        out,_ = self.rnn(seq)
        h,_ = pad_packed_sequence(out,batch_first=True,total_length=x.shape[1])
        return self.head(temporal_pool(self.norm(h),lengths))


class Attention(TCN):
    def __init__(self,classes):
        super().__init__(classes)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            128,4,256,.2,activation='gelu',batch_first=True,norm_first=True) for _ in range(3))
        self.register_buffer('freq',torch.exp(-math.log(10000)*torch.arange(64)/64))

    def forward(self,x,lengths,return_sequence=False):
        time = torch.arange(x.shape[1],device=x.device)
        pad = time[None]>=lengths[:,None]
        angles = time[:,None]*self.freq
        h = self.input(x)+torch.cat([angles.sin(),angles.cos()],dim=1)
        for block in self.blocks:
            h = block(h,src_key_padding_mask=pad)
        sequence = self.norm(h).masked_fill(pad[...,None],0)
        logits = self.head(temporal_pool(sequence,lengths))
        return (logits,sequence) if return_sequence else logits


def candidate(name,classes,mean,std):
    if name in ("graph","adaptive_gcn","multi_gcn"):
        from architectures.graph_candidates import GraphCandidate
        return GraphCandidate(classes,mean,std,name)
    model = {'tcn':TCN,'separable':TCN,'bigru':Recurrent,'attention':Attention}[name](classes)
    if name=='separable':
        for block in model.blocks:
            for i,conv in enumerate(block.convs):
                block.convs[i] = nn.Sequential(
                    nn.Conv1d(128,128,3,groups=128,dilation=conv.dilation,padding=conv.padding),
                    nn.Conv1d(128,128,1))
    model.input = WorldInput(model.input)
    return Geometry(model,mean,std,relations=True)
