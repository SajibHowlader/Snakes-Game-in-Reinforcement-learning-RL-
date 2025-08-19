import torch
import torch.nn as nn
import random
import numpy as np
from collections import deque

class DuelingDQN(nn.Module):
    def __init__(self,in_dim,out_dim):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(in_dim,256), nn.ReLU(),
        )
        self.value   = nn.Sequential(
            nn.Linear(256,256), nn.ReLU(), nn.Linear(256,1)
        )
        self.adv     = nn.Sequential(
            nn.Linear(256,256), nn.ReLU(), nn.Linear(256,out_dim)
        )
    def forward(self,x):
        x  = self.feature(x)
        v  = self.value(x)
        a  = self.adv(x)
        return v + (a - a.mean(1,True))

class ReplayBuffer:
    def __init__(self,cap): self.buf=deque(maxlen=cap)
    def push(self,s,a,r,ns,d): self.buf.append((s,a,r,ns,d))
    def sample(self,N):
        batch=random.sample(self.buf,N)
        s,a,r,ns,d=zip(*batch)
        return (np.array(s),np.array(a),np.array(r,dtype=np.float32),
                np.array(ns),np.array(d,dtype=np.float32))
    def __len__(self): return len(self.buf)
