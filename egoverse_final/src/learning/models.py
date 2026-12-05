"""Matched-information feedforward and recurrent human-motion regressors."""
import torch
from torch import nn

class PrefixModel(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='prefix_mlp':
            self.encoder=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,32));context=32
        elif kind=='prefix_gru':
            self.gru=nn.GRU(4,40,batch_first=True);context=40
        else:raise ValueError(kind)
        self.decoder=nn.Sequential(nn.Linear(context+5,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,3))
    def forward(self,sequence,geometry,phases):
        if self.kind=='prefix_mlp':context=self.encoder(sequence.flatten(1))
        else:_,h=self.gru(sequence);context=h[0]
        if phases.ndim==1:phases=phases[None].expand(len(sequence),-1)
        alpha=geometry[:,2:3];u=(phases-alpha)/(1-alpha)
        x=torch.cat([context[:,None].expand(-1,phases.shape[1],-1),geometry[:,None].expand(-1,phases.shape[1],-1),phases[:,:,None],u[:,:,None]],-1)
        residual=self.decoder(x)
        anchor=sequence[:,-1,:3];goal=torch.stack([torch.ones_like(geometry[:,1]),torch.zeros_like(geometry[:,1]),geometry[:,1]],-1)
        line=(1-u[:,:,None])*anchor[:,None]+u[:,:,None]*goal[:,None]
        return line+4*u[:,:,None]*(1-u[:,:,None])*residual

