"""Small fixed downstream network; no data reads or fitting on import."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


class EndpointMLP(nn.Module):
    def __init__(self, input_dimension=26):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(input_dimension,64),nn.ReLU(),
            nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def predict_raw(model, raw_x, x_mean, x_scale, y_min, y_span):
    x=(np.asarray(raw_x,dtype=np.float64)-np.asarray(x_mean))/np.asarray(x_scale)
    with torch.no_grad():
        pred=model(torch.as_tensor(x,dtype=torch.float64)).cpu().numpy()
    result=pred*float(y_span)+float(y_min)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite prediction; no clipping or repair.')
    return result
