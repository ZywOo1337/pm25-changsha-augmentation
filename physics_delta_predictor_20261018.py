"""Current-minus-previous environment branch, initialized to zero contribution."""
from positive_endpoint_models_20261017 import PositiveEndpointMLP
import torch
from torch import nn


class EnvironmentDeltaMLP(PositiveEndpointMLP):
    def __init__(self,y_min,y_span,y_mean):
        super().__init__(y_min,y_span,y_mean,input_dimension=26)
        self.delta=nn.Linear(20,64,bias=False,dtype=torch.float64)
        nn.init.zeros_(self.delta.weight)
        self.input_dimension=46

    def latent(self,x):
        first=self.layers[0](x[:,:26])+self.delta(x[:,26:])
        return self.layers[4](self.layers[3](self.layers[2](self.layers[1](first)))).squeeze(-1)
