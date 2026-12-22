"""Separate historical memory supervision from an absolute concentration head.

All arms use the same architecture. The caller supplies level or innovation
targets for the memory head, and selects whether the absolute concentration
loss can update the memory encoder. The final prediction is an absolute
nonnegative concentration; it is never yesterday's PM plus a predicted delta.
These are matched engineering adaptations, not claims that all level
information has been removed from the representation.
"""
from sequence_context_model_20261018 import SequenceContextMLP
import torch
from torch import nn


class InnovationMemoryMLP(SequenceContextMLP):
    """Added state keys: memory_head.weight[1,16], memory_head.bias[1]."""
    def __init__(self, y_min, y_span, y_mean):
        super().__init__(y_min, y_span, y_mean)
        # Ordinary nonzero Linear/Kaiming initialization; copied identically
        # across all three arms by the runner after its fixed seed is set.
        self.memory_head = nn.Linear(16, 1, bias=True, dtype=torch.float64)

    @staticmethod
    def absolute_features(x):
        if x.ndim != 2 or x.shape[1] != 46:
            raise ValueError("Expected normalized endpoint inputs [batch,46].")
        # Zero in the frozen normalized coordinate system: constant training
        # reference, not a fabricated zero raw concentration.
        return torch.cat((x[:, :20], torch.zeros_like(x[:, 20:26]), x[:, 26:]), dim=1)

    def memory_output(self, context):
        """Unconstrained scalar: target semantics are fixed by the arm protocol."""
        return self.memory_head(self.context_features(context)[:, :, -1]).squeeze(-1)

    def latent(self, x, context=None, detach_memory=True):
        x = self.absolute_features(x)
        first = self.layers[0](x[:, :26]) + self.delta(x[:, 26:])
        if context is not None:
            if context.shape[0] != x.shape[0]:
                raise ValueError("Endpoint and context batch sizes differ.")
            memory = self.context_features(context)[:, :, -1]
            first = first + self.context_head(memory.detach() if detach_memory else memory)
        return self.layers[4](self.layers[3](self.layers[2](self.layers[1](first)))).squeeze(-1)

    def forward_raw(self, x, context=None, detach_memory=True):
        return self.raw_from_latent(self.latent(x, context, detach_memory))

    def raw_output(self, x, context=None, detach_memory=True):
        return self.forward_raw(x, context, detach_memory)

    def forward(self, x, context=None, detach_memory=True):
        return (self.raw_output(x, context, detach_memory) - self.y_min) / self.y_span

    def link_metadata(self):
        info = super().link_metadata()
        info.update(memory_head="Linear(16,1), ordinary nonzero initialization",
                    absolute_direct_PM_columns="normalized columns20:26 held at zero",
                    history_still_available="all past PM context retained in learned memory",
                    detach_memory="runtime arm setting; stop absolute-head gradient into encoder only",
                    memory_auxiliary="caller-defined real-only normalized level or innovation MSE",
                    output_rule="absolute positive concentration, never persistence plus delta",
                    removal_of_all_level_information_proved=False)
        return info

