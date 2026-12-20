import torch
from torch import nn
import torch.nn.functional as F
from preprocessing.full_slovo_features import N_INPUT

class Net(nn.Module):
    def __init__(self,classes):
        super().__init__();self.c1=nn.Conv1d(N_INPUT,96,3,padding=1);self.c2=nn.Conv1d(96,96,3,padding=1);self.drop=nn.Dropout(.3)
        self.head=nn.Sequential(nn.Linear(96*8,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,classes))
    def forward(self,x,lengths):
        valid=(torch.arange(x.shape[1],device=x.device)[None,None,:]<lengths[:,None,None]).to(x.dtype)
        z=F.relu(self.c1(x.transpose(1,2)))*valid;z=self.drop(F.relu(self.c2(z))*valid);parts=[]
        for i,n in enumerate(lengths.tolist()):parts.append(F.adaptive_avg_pool1d(z[i:i+1,:,:n],8))
        return self.head(torch.cat(parts).flatten(1))
