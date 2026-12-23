"""Sparse world repairs appended before clip-wide temporal augmentation."""
import hashlib
import json
import numpy as np

MODELS = dict(zip(('F0','F1','F2','F3','F4'),('measured','all','hard','soft','weighted')))


H_MODELS={'H0':'measured','H3':'all','H4':'hard','H5':'soft','H5w':'weighted'}


class Repairs:
    def __init__(self,root,part):
        cfg = json.loads((root/'config.json').read_bytes())
        path = root/f'{part}.npz'
        if cfg['version']!=('H1' if root.name=='series-h' else 'F1') or hashlib.sha256(path.read_bytes()).hexdigest()!=cfg['hashes'][path.name]:
            raise ValueError('Changed F data')
        with np.load(path) as z:
            self.frames,self.slots,self.xyz,self.conf = [z[k] for k in ('frames','slots','xyz','confidence')]

    def append(self,clip,start,end):
        l,b = np.searchsorted(self.frames,[start,end])
        t,s = self.frames[l:b]-start,self.slots[l:b]
        x = np.zeros((len(clip),373),dtype='f')
        x[:,:353] = clip
        if len(t):
            if x[t,351+s].any() or not x[t,220+s].all():
                raise ValueError('Repair not aligned with D6')
            x[:,225:351].reshape(-1,2,21,3)[t,s] = self.xyz[l:b]
            x[t,351+s] = 1
            x[t,353+s] = 1
            x[:,355:].reshape(-1,2,9)[t,s] = self.conf[l:b]
        return x
