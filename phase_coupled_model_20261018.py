"""Predicted-phase soft mixture of positive absolute-concentration experts."""
from turn_phase_model_20261018 import TurnPhaseMLP
import torch
from torch import nn


class PhaseCoupledMLP(TurnPhaseMLP):
    def __init__(self,y_min,y_span,y_mean):
        super().__init__(y_min,y_span,y_mean)
        self.expert_delta=nn.Linear(32,5,dtype=torch.float64)
        nn.init.zeros_(self.expert_delta.weight)
        nn.init.zeros_(self.expert_delta.bias)

    def expert_normalized(self,h):
        z=self.layers[4](h)+self.expert_delta(h)
        return (self.raw_from_latent(z)-self.y_min)/self.y_span

    def outputs(self,x,context=None):
        h=self.shared(x,context)
        logits=self.phase_head(h)
        expert=self.expert_normalized(h)
        normalized=(torch.softmax(logits,dim=1)*expert).sum(dim=1)
        raw=normalized*self.y_span+self.y_min
        return normalized,raw,logits,h

    def forward_raw(self,x,context=None):return self.outputs(x,context)[1]
    def raw_output(self,x,context=None):return self.outputs(x,context)[1]
    def forward(self,x,context=None):return self.outputs(x,context)[0]
