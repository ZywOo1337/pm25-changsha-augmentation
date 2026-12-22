"""Shared nonnegative output link for the fixed MSE/EPL endpoint study.

This module performs no data reading or fitting.  The common concentration
link, its training-only offset, and its altered gradient geometry form one
intervention.  Comparison with the old linear output is not an isolated proof
of a physical-domain constraint effect or a new physical/chemical mechanism.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
import sklearn  # Initialize the compatible local OpenMP runtime before torch.
import numpy as np
import torch
from torch import nn


def inverse_softplus(value):
    """Stable inverse of log(1+exp(x)) for a finite strictly positive scalar."""
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Inverse softplus requires a positive finite value.")
    result = value+math.log(-math.expm1(-value))
    if not math.isfinite(result):
        raise FloatingPointError("The training-only inverse softplus offset is nonfinite.")
    return result


class PositiveEndpointMLP(nn.Module):
    def __init__(self, y_min, y_span, y_mean, input_dimension=26):
        super().__init__()
        minimum, span, mean = float(y_min), float(y_span), float(y_mean)
        if (not all(math.isfinite(x) for x in (minimum, span, mean)) or
                minimum < 0 or span <= 0 or mean <= 0 or
                mean < minimum or mean > minimum+span):
            raise ValueError("Pass consistent finite nonnegative training target statistics.")
        if not isinstance(input_dimension, int) or input_dimension <= 0:
            raise ValueError("The input dimension must be a positive integer.")
        self.input_dimension = input_dimension
        # Preserve ordinary PyTorch Linear initialization and its RNG call
        # order; MSE/EPL copy one shared initial state in the runner.  The
        # module is converted to CPU float64 after the usual initialization.
        self.layers = nn.Sequential(
            nn.Linear(input_dimension, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.register_buffer("y_min", torch.tensor(minimum, dtype=torch.float64))
        self.register_buffer("y_span", torch.tensor(span, dtype=torch.float64))
        self.register_buffer("y_mean", torch.tensor(mean, dtype=torch.float64))
        self.register_buffer("offset", torch.tensor(inverse_softplus(mean/span), dtype=torch.float64))
        self.double()

    def latent(self, x):
        return self.layers(x).squeeze(-1)

    def raw_from_latent(self, latent):
        shifted = latent+self.offset
        # logaddexp gives the stable softplus without an exponent clamp or a
        # piecewise approximation threshold.  Very negative finite logits may
        # underflow to exactly zero: nonnegative, without imposing a floor.
        return self.y_span*torch.logaddexp(shifted, torch.zeros_like(shifted))

    def forward_raw(self, x):
        return self.raw_from_latent(self.latent(x))

    def raw_output(self, x):
        """Direct concentration output, before any normalization arithmetic."""
        return self.forward_raw(x)

    def forward(self, x):
        """Return the original fixed training min--max normalized prediction."""
        return (self.raw_output(x)-self.y_min)/self.y_span

    def link_metadata(self):
        return dict(
            link="raw = y_span * softplus(latent + offset)",
            implementation="softplus(z) = torch.logaddexp(z, 0)",
            normalized_output="(raw-y_min)/y_span",
            y_min=float(self.y_min), y_span=float(self.y_span),
            y_mean=float(self.y_mean), offset=float(self.offset),
            offset_rule="inverse_softplus(training_y_raw_mean/training_y_span)",
            reference_scope="Caller-supplied current-training-prefix statistics only",
            raw_at_zero_latent=float(self.raw_from_latent(torch.zeros((), dtype=torch.float64))),
            exact_mean_initialization=False,
            initialization_note="Zero latent anchors the training mean; default random latent values do not guarantee the actual initial mean equals it",
            dtype=str(self.y_min.dtype), architecture=[self.input_dimension, 64, 32, 1],
            output_lower_bound=0., output_upper_bound=None,
            output_clipping=False, new_chemical_mechanism=False,
            comparison_scope="Link, offset and initialization/gradient geometry change together relative to the old linear model",
        )

    @classmethod
    def from_state_dict(cls, state):
        """Restore parameters and all fixed constants from tensor state only."""
        if not isinstance(state, Mapping):
            raise TypeError("Expected a plain tensor state_dict, not a pickled model.")
        input_dimension = int(state["layers.0.weight"].shape[1])
        result = cls(float(state["y_min"]), float(state["y_span"]),
                     float(state["y_mean"]), input_dimension=input_dimension)
        result.load_state_dict(state, strict=True)
        result.eval()
        return result


def predict_raw(model, raw_x, x_mean, x_scale, y_min=None, y_span=None):
    """Use the saved training X scaler and the model's direct concentration link.

    Optional y_min/y_span keep the old helper's call signature compatible and
    are checked against the saved buffers.  Direct raw evaluation is algebra-
    ically the same inverse normalization, but avoids tiny negative values
    caused by subtracting and adding y_min around a softplus underflow.  No
    clipping or projection is applied to the resulting concentrations.
    """
    if not isinstance(model, PositiveEndpointMLP):
        raise TypeError("This helper requires the common positive endpoint model.")
    for supplied, saved in ((y_min, model.y_min), (y_span, model.y_span)):
        if supplied is not None and float(supplied) != float(saved):
            raise ValueError("The provided inverse-normalization reference differs from saved buffers.")
    raw = np.asarray(raw_x, dtype=np.float64)
    center, scale = np.asarray(x_mean, dtype=np.float64), np.asarray(x_scale, dtype=np.float64)
    if (raw.ndim != 2 or raw.shape[1] != model.input_dimension or
            center.shape != (model.input_dimension,) or scale.shape != center.shape or
            not all(np.isfinite(array).all() for array in (raw, center, scale)) or (scale <= 0).any()):
        raise ValueError("Provide finite 2D features and their positive fixed training scale.")
    normalized = (raw-center)/scale
    with torch.no_grad():
        result = model.raw_output(torch.as_tensor(normalized, dtype=torch.float64)).cpu().numpy()
    if not np.isfinite(result).all() or (result < 0).any():
        raise FloatingPointError("The direct nonnegative concentration link produced an invalid output.")
    return result
