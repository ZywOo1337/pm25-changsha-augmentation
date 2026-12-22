"""Shared-state concentration/turning-phase auxiliary network.

Absolute concentration retains all original46 features, all PM gradients and
the pooled context of P_pool. Phase labels are supervision only, never gates.
"""
from collections.abc import Mapping
from sequence_context_model_20261018 import SequenceContextMLP
import torch
from torch import nn


class TurnPhaseMLP(SequenceContextMLP):
    def __init__(self, y_min, y_span, y_mean):
        super().__init__(y_min, y_span, y_mean)
        self.phase_head = nn.Linear(32, 5, dtype=torch.float64)

    def shared(self, x, context=None):
        first = self.layers[0](x[:, :26]) + self.delta(x[:, 26:])
        if context is not None:
            first = first + self.context_head(self.context_features(context)[:, :, -1])
        return self.layers[3](self.layers[2](self.layers[1](first)))

    def outputs(self, x, context=None):
        h = self.shared(x, context)
        z = self.layers[4](h).squeeze(-1)
        raw = self.raw_from_latent(z)
        return (raw-self.y_min)/self.y_span, raw, self.phase_head(h), h

    def latent(self, x, context=None):
        return self.layers[4](self.shared(x, context)).squeeze(-1)

    @classmethod
    def from_state_dict(cls, state):
        if not isinstance(state, Mapping):
            raise TypeError('Expected saved state dictionary')
        model = cls(float(state['y_min']), float(state['y_span']), float(state['y_mean']))
        model.load_state_dict(state, strict=True)
        return model.eval()
