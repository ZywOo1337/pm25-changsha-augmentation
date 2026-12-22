"""Train-scaled, loss-only adaptation of IJCAI 2024 EPL Equation 4.

Primary sources:
  https://www.ijcai.org/proceedings/2024/0568.pdf
  https://raw.githubusercontent.com/Ldiper/EPL/main/EPL.ipynb

This is not the paper's EWT/attention/LSTM framework.  Its three error branches
are preserved, on one min--max target scale fitted to the supplied training
targets.  The explicit zero-anchored 10-unit histogram rule below resolves
ambiguities in the paper and differs from the notebook's inferred bin width
and extra next-bin condition.  Lambda=2 is the frozen scalar-task adaptation,
not evidence that the present same-day estimation task has a forecast horizon.
"""
from __future__ import annotations

import math
import sklearn  # Initialize this host's compatible OpenMP runtime before torch.
import numpy as np
import torch

PAPER_URL = "https://www.ijcai.org/proceedings/2024/0568.pdf"
CODE_URL = "https://raw.githubusercontent.com/Ldiper/EPL/main/EPL.ipynb"
LAMBDA = 2.0


class EPLNotApplicableError(ValueError):
    """The frozen training-only threshold or target scale is unavailable."""


def fit_training_reference(y_raw, bin_width=10.0):
    """Return the JSONable target scale and fully specified histogram crossing.

    No files are read and no regressor is fitted.  The caller must provide only
    the current training prefix's fit-eligible concentration targets, in raw
    micrograms per cubic metre.  Validation targets must never enter here.

    Bins start at zero, end at ceil(maximum/bin_width)*bin_width, and have exact
    declared width.  Numpy includes the upper endpoint in the final bin.  The
    first maximum-count bin is the mode in a tie.  Search strictly right of it
    for current mass <1/Delta and preceding mass >=1/Delta.  No next-bin test,
    fallback quantile or fallback concentration threshold is used.
    """
    values = np.asarray(y_raw, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise EPLNotApplicableError("Training targets must be a nonempty one-dimensional array.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise EPLNotApplicableError("Histogram calibration requires finite nonnegative raw targets.")
    width = float(bin_width)
    if not math.isfinite(width) or width <= 0:
        raise EPLNotApplicableError("The declared physical histogram bin width must be positive.")
    minimum, maximum = float(values.min()), float(values.max())
    span = maximum-minimum
    if span <= 0 or not math.isfinite(span):
        raise EPLNotApplicableError("A positive finite fixed training target span is required.")
    endpoint = math.ceil(maximum/width)*width
    # The small stop epsilon includes the intended final edge; it does not
    # alter any edge or pad another full bin beyond that fixed endpoint.
    edges = np.arange(0., endpoint+width*1e-9, width, dtype=np.float64)
    if len(edges) < 2 or not edges[-1] >= maximum:
        raise EPLNotApplicableError("The frozen raw histogram does not cover the training targets.")
    counts, edges = np.histogram(values, bins=edges)
    if int(counts.sum()) != len(values):
        raise EPLNotApplicableError("Histogram mass does not equal the full provided training mass.")
    delta = len(counts)
    mode_bin = int(np.argmax(counts))
    average_mass = 1./delta
    masses = counts/len(values)
    selected = next((index for index in range(mode_bin+1, delta)
                     if masses[index] < average_mass and masses[index-1] >= average_mass), None)
    if selected is None:
        raise EPLNotApplicableError("No prescribed descending mass crossing right of the mode; EPL is not applicable.")
    gamma = float(edges[selected])
    normalized = (gamma-minimum)/span
    if not 0 <= normalized <= 1:
        raise EPLNotApplicableError("The selected histogram boundary is outside the training target range.")
    return dict(
        gamma_raw=gamma, gamma_normalized=float(normalized), y_min=minimum,
        y_max=maximum, y_span=float(span), histogram_edges=edges.tolist(),
        histogram_counts=counts.astype(int).tolist(), histogram_mass=masses.tolist(),
        mode_bin=mode_bin, selected_bin=int(selected), bin_width=width,
        n=int(len(values)), n_bins=int(delta), average_bin_mass=float(average_mass),
        n_extreme=int((values >= gamma).sum()), n_normal=int((values < gamma).sum()),
        lam=LAMBDA, raw_target_unit="ug/m3", normalization="(target-y_min)/y_span",
        rule="Zero-anchored exact-width bins; first right-of-mode current<1/Delta and previous>=1/Delta; no next-bin rule",
        upper_endpoint_rule="numpy histogram final bin includes its right endpoint",
        mode_tie_rule="first maximum-count bin",
        scope="All supplied fit-eligible training targets only; never re-estimated within a batch or epoch",
        adaptation="Loss-only MLP study; explicit histogram engineering adaptation and lambda=2 scalar-task convention; no EWT framework reproduction",
        source_paper=PAPER_URL, source_code=CODE_URL,
    )


def _validate(pred_norm, target_norm, gamma_normalized, lam):
    if not isinstance(pred_norm, torch.Tensor) or not isinstance(target_norm, torch.Tensor):
        raise TypeError("Prediction and target must be torch tensors.")
    if (pred_norm.shape != target_norm.shape or pred_norm.dtype != target_norm.dtype or
            pred_norm.device != target_norm.device or not torch.is_floating_point(pred_norm)):
        raise ValueError("Prediction and target must have identical floating shape, dtype and device.")
    if pred_norm.numel() == 0:
        raise ValueError("An empty loss batch is not defined.")
    gamma, penalty_scale = float(gamma_normalized), float(lam)
    if not math.isfinite(gamma) or not math.isfinite(penalty_scale) or penalty_scale <= 0:
        raise ValueError("Gamma must be finite and lambda must be finite and positive.")
    if not bool(torch.isfinite(pred_norm).all()) or not bool(torch.isfinite(target_norm).all()):
        raise FloatingPointError("Nonfinite predictions or targets; do not silently continue training.")
    error = pred_norm-target_norm
    if not bool(torch.isfinite(error).all()):
        raise FloatingPointError("The actual prediction error overflowed.")
    return error, gamma, penalty_scale


def epl_pointwise(pred_norm, target_norm, gamma_normalized, lam=LAMBDA):
    """Equation-4 branches without clipping, smoothing or unused exp overflow.

    x=prediction-target, with both tensors on the same fixed training scale.
    Normal y<gamma: x².  Extreme underprediction: exp(-x)-1.  Extreme
    overprediction, including x=0: exp(x/lambda)-1.

    torch.where does not lazily evaluate its arguments.  Zero the unselected
    exponent inputs BEFORE expm1 so a large normal error cannot create an
    irrelevant exponential overflow.  Selected exponent overflow is a real
    numerical failure and raises; it never triggers clipping or a new loss.

    At an exact extreme fit x=0, the selected nonnegative branch has gradient
    +1/lambda.  The left derivative is -1; this original kink is not smoothed.
    """
    error, gamma, penalty_scale = _validate(pred_norm, target_norm, gamma_normalized, lam)
    extreme = target_norm >= gamma
    under = extreme & (error < 0)
    over = extreme & ~under
    zero = torch.zeros_like(error)
    normal_error = torch.where(~extreme, error, zero)
    under_argument = torch.where(under, -error, zero)
    over_argument = torch.where(over, error/penalty_scale, zero)
    normal_loss = normal_error.square()
    under_loss = torch.expm1(under_argument)
    over_loss = torch.expm1(over_argument)
    result = torch.where(~extreme, normal_loss, torch.where(under, under_loss, over_loss))
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("A selected EPL branch overflowed; this run must record numerical failure.")
    return result


def epl_mean(pred_norm, target_norm, gamma_normalized, lam=LAMBDA):
    """Mean of the unchanged pointwise loss; shared batch reduction with MSE."""
    result = epl_pointwise(pred_norm, target_norm, gamma_normalized, lam).mean()
    if not bool(torch.isfinite(result)):
        raise FloatingPointError("EPL mean reduction overflowed.")
    return result
