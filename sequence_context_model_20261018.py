"""Seven-step causal context branch for the positive 46-feature endpoint MLP.

The added branch uses two ordinary causal Conv1d layers; this is an engineering
ablation, not a reproduction of a complete published forecasting method. Its
zero-initialized output head preserves the supplied endpoint model's initial
function. Every experimental arm uses the same module and parameter count;
ordered versus pooled context is constructed outside this module.

Added trainable state keys are ``conv_a.weight``, ``conv_a.bias``,
``conv_b.weight``, ``conv_b.bias``, and ``context_head.weight``. Existing
``layers.*`` and ``delta.weight`` names remain unchanged.
"""
from __future__ import annotations

from collections.abc import Mapping

from physics_delta_predictor_20261018 import EnvironmentDeltaMLP
import torch
from torch import nn
from torch.nn import functional as F


class SequenceContextMLP(EnvironmentDeltaMLP):
    context_channels = 42
    context_steps = 7

    def __init__(self, y_min, y_span, y_mean):
        super().__init__(y_min, y_span, y_mean)
        self.conv_a = nn.Conv1d(42, 16, kernel_size=3, dilation=1,
                                bias=True, dtype=torch.float64)
        self.conv_b = nn.Conv1d(16, 16, kernel_size=3, dilation=2,
                                bias=True, dtype=torch.float64)
        self.context_head = nn.Linear(16, 64, bias=False, dtype=torch.float64)
        nn.init.zeros_(self.context_head.weight)

    def context_features(self, context):
        """Return causal encodings at every step, shape [batch, 16, 7].

        Output at index t can depend only on context indices <= t. Left zero
        padding, rather than symmetric padding, keeps that property explicit.
        Input must already use the fixed training-only context scaler.
        """
        if context.ndim != 3 or tuple(context.shape[1:]) != (42, 7):
            raise ValueError("Expected normalized context with shape [batch,42,7].")
        first = torch.relu(self.conv_a(F.pad(context, (2, 0))))
        return torch.relu(self.conv_b(F.pad(first, (4, 0))))

    def latent(self, x, context=None):
        if x.ndim != 2 or x.shape[1] != 46:
            raise ValueError("Expected normalized endpoint features [batch,46].")
        first = self.layers[0](x[:, :26]) + self.delta(x[:, 26:])
        if context is not None:
            if context.shape[0] != x.shape[0]:
                raise ValueError("Endpoint and context batch sizes differ.")
            first = first + self.context_head(self.context_features(context)[:, :, -1])
        return self.layers[4](self.layers[3](self.layers[2](
            self.layers[1](first)))).squeeze(-1)

    def forward_raw(self, x, context=None):
        return self.raw_from_latent(self.latent(x, context))

    def raw_output(self, x, context=None):
        return self.forward_raw(x, context)

    def forward(self, x, context=None):
        return (self.raw_output(x, context) - self.y_min) / self.y_span

    def link_metadata(self):
        info = super().link_metadata()
        info.update(context_shape=[42, 7], context_encoding="causal Conv1d(42,16,k3,d1), ReLU; causal Conv1d(16,16,k3,d2), ReLU; last step",
                    context_head="biasless Linear(16,64), initialized to zero",
                    context_addition="added before the existing first ReLU",
                    context_future_inputs=False,
                    full_paper_reproduction=False)
        return info

    @classmethod
    def from_state_dict(cls, state):
        if not isinstance(state, Mapping):
            raise TypeError("Expected a tensor state dictionary.")
        model = cls(float(state["y_min"]), float(state["y_span"]),
                    float(state["y_mean"]))
        model.load_state_dict(state, strict=True)
        return model.eval()

