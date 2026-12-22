"""Auditable RankSim adaptation; no dataset access or model fitting on import.

Attribution: Gong, Mori & Tung, "RankSim: Ranking Similarity Regularization
for Deep Imbalanced Regression", ICML 2022.
Copyright (c) 2021-present, Royal Bank of Canada. All rights reserved.
The ranking solver and batchwise regularizer are adapted from:
https://github.com/BorealisAI/ranksim-imbalanced-regression
https://raw.githubusercontent.com/BorealisAI/ranksim-imbalanced-regression/main/agedb-dir/ranking.py
https://raw.githubusercontent.com/BorealisAI/ranksim-imbalanced-regression/main/agedb-dir/ranksim.py
Upstream license: Creative Commons Attribution-NonCommercial-ShareAlike 4.0
https://creativecommons.org/licenses/by-nc-sa/4.0/
https://raw.githubusercontent.com/BorealisAI/ranksim-imbalanced-regression/main/LICENSE
This adapted module is distributed under that same license, without warranty.
Upstream ranking.py acknowledges Marin Vlastelica et al.'s blackbox-backprop:
https://github.com/martius-lab/blackbox-backprop

Modifications (2026-10-17): retain input floating dtype rather than forcing
float32; vectorize independent anchor rows while preserving anchor-SUM /
neighbor-MEAN reduction and the same blackbox upstream gradients; specify
stable tie order; accept pre-frozen exact-label duplicate selections made by
an independent Python RNG; expose the existing positive MLP hidden layer.
The caller's gamma/lambda reciprocal scaling is a task-specific adaptation,
not a reproduction of the upstream benchmark's hyperparameter recipe.

The backward is a blackbox surrogate, NOT the actual derivative of sorting.
Normal finite-difference gradcheck of the discontinuous rank objective is
therefore not an appropriate correctness test.
"""
from __future__ import annotations

import math
import random
import sklearn  # Initialize the project's compatible local runtime first.
import numpy as np
import torch
import torch.nn.functional as F

AUTHOR_DENOMINATOR_EPSILON = 1e-8
COSINE_NORM_EPSILON = 1e-12
SOURCE_REPOSITORY = "https://github.com/BorealisAI/ranksim-imbalanced-regression"
SOURCE_LICENSE = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
TIE_POLICY = "stable ascending argsort then flip; equal scores prefer larger original column index"


def _score_tensor(scores):
    if not isinstance(scores, torch.Tensor) or scores.ndim != 2:
        raise ValueError("Scores must be a two-dimensional floating tensor.")
    if not scores.is_floating_point() or scores.shape[0] < 1 or scores.shape[1] < 1:
        raise ValueError("Scores must contain at least one finite floating row and column.")
    if not bool(torch.isfinite(scores).all()):
        raise FloatingPointError("Ranking scores are nonfinite.")
    return scores


def rank_normalized(scores):
    """Descending ordinal ranks in {1/m,...,1}, preserving floating dtype.

    This is the upstream double-argsort-and-flip formula. A stable first sort
    explicitly defines its otherwise unspecified tie ordering. The inverse
    permutation consists of unique integers; stability of its sort is benign.
    """
    _score_tensor(scores)
    descending_permutation = torch.argsort(scores, dim=1, stable=True).flip(1)
    ordinal = torch.argsort(descending_permutation, dim=1, stable=True)
    return (ordinal.to(dtype=scores.dtype)+1)/scores.shape[1]


class _SurrogateRank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, lambda_val):
        value = float(lambda_val)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("The interpolation strength must be positive and finite.")
        ranks = rank_normalized(scores)
        ctx.lambda_val = value
        ctx.save_for_backward(scores, ranks)
        return ranks

    @staticmethod
    def backward(ctx, grad_output):
        scores, ranks = ctx.saved_tensors
        if grad_output.shape != ranks.shape or not bool(torch.isfinite(grad_output).all()):
            raise FloatingPointError("The blackbox upstream gradient has an invalid shape/value.")
        perturbed = scores+ctx.lambda_val*grad_output
        perturbed_ranks = rank_normalized(perturbed)
        gradient = -(ranks-perturbed_ranks)/(ctx.lambda_val+AUTHOR_DENOMINATOR_EPSILON)
        return gradient, None


def surrogate_rank(scores, lambda_val):
    """Rank forward with the author's blackbox surrogate backward."""
    return _SurrogateRank.apply(scores, lambda_val)


def choose_unique_indices(y_raw, rng):
    """Freeze the author's exact-label duplicate subset with an independent RNG.

    If all labels differ, preserve their original batch order and consume no
    random numbers. Otherwise, iterate sorted unique labels and choose one
    local batch position uniformly from each exact-equality group. No bins,
    quantization, tolerance, resampling of regression rows, or label changes.
    """
    labels = np.asarray(y_raw, dtype=np.float64)
    if labels.ndim != 1 or len(labels) < 1 or not np.isfinite(labels).all():
        raise ValueError("Duplicate selection requires a finite nonempty one-dimensional label array.")
    if not isinstance(rng, random.Random):
        raise TypeError("Pass an independent random.Random instance.")
    unique = np.unique(labels)
    if len(unique) == len(labels):
        return np.arange(len(labels), dtype=np.int64)
    return np.asarray([rng.choice(np.flatnonzero(labels == value).tolist())
                       for value in unique], dtype=np.int64)


def _selection_indices(labels, unique_indices):
    if isinstance(unique_indices, torch.Tensor):
        if unique_indices.ndim != 1 or unique_indices.dtype != torch.int64:
            raise ValueError("Frozen unique positions must be a one-dimensional int64 vector.")
        positions = unique_indices.to(device=labels.device)
    else:
        arr = np.asarray(unique_indices)
        if arr.ndim != 1 or arr.dtype != np.int64:
            raise ValueError("Frozen unique positions must be a one-dimensional int64 vector.")
        positions = torch.as_tensor(arr, dtype=torch.int64, device=labels.device)
    if (len(positions) < 1 or bool((positions < 0).any()) or
            bool((positions >= len(labels)).any()) or
            len(torch.unique(positions)) != len(positions)):
        raise ValueError("Frozen positions must be nonempty, distinct and inside this batch.")
    chosen_labels = labels[positions]
    if len(torch.unique(chosen_labels)) != len(chosen_labels):
        raise ValueError("Frozen positions must contain at most one row per exact label.")
    if len(chosen_labels) != len(torch.unique(labels)):
        raise ValueError("Frozen positions must represent every unique label exactly once.")
    return positions


def rank_regularizer(hidden32, y_raw, lambda_val, unique_indices):
    """Return sum_anchor mean_neighbor squared rank discrepancy, including self.

    Scores are the same cosine matrix as upstream F.normalize(...), eps=1e-12.
    Each row retains its own MSE gradient: vectorization does not divide the
    scalar loss by the number of anchors. Labels are used only for this
    training regularizer; the prediction head and inference do not use them.
    """
    if (not isinstance(hidden32, torch.Tensor) or hidden32.ndim != 2 or
            not hidden32.is_floating_point() or hidden32.shape[0] < 1 or
            hidden32.shape[1] < 1 or not bool(torch.isfinite(hidden32).all())):
        raise ValueError("Hidden features must be a finite nonempty 2D floating tensor.")
    labels = torch.as_tensor(y_raw, dtype=hidden32.dtype, device=hidden32.device)
    if labels.ndim != 1 or len(labels) != len(hidden32) or not bool(torch.isfinite(labels).all()):
        raise ValueError("Raw targets must be a finite 1D vector matching the batch.")
    value = float(lambda_val)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("The interpolation strength must be positive and finite.")
    positions = _selection_indices(labels, unique_indices)
    hidden, selected_labels = hidden32[positions], labels[positions]
    if len(positions) == 1:
        return hidden.sum()*0  # connected zero: legal backward, no model update
    normalized_hidden = F.normalize(hidden, p=2, dim=1, eps=COSINE_NORM_EPSILON)
    similarities = normalized_hidden @ normalized_hidden.T
    target_similarity = -torch.abs(selected_labels[:, None]-selected_labels[None, :])
    target_ranks = rank_normalized(target_similarity)
    feature_ranks = surrogate_rank(similarities, value)
    return ((feature_ranks-target_ranks)**2).mean(dim=1).sum()


def hidden_and_prediction(model, x):
    """Expose existing post-ReLU 32D features and the identical normalized head.

    No labels are passed to the predictor, and no module/state is modified.
    The existing raw link remains nonnegative with no upper cap or clipping.
    """
    hidden = model.layers[:-1](x)
    latent = model.layers[-1](hidden).squeeze(-1)
    prediction = (model.raw_from_latent(latent)-model.y_min)/model.y_span
    return hidden, prediction


def implementation_metadata():
    return dict(
        source_repository=SOURCE_REPOSITORY, source_license=SOURCE_LICENSE,
        paper="Gong, Mori & Tung, ICML 2022, RankSim",
        raw_label_similarity="-abs(y_i-y_j)", feature_similarity="cosine of last ReLU hidden features",
        rank_formula="(argsort(argsort(scores, stable=True).flip(1), stable=True)+1)/m",
        rank_dtype="preserve input floating dtype; experiment uses float64",
        tie_policy=TIE_POLICY, cosine_norm_epsilon=COSINE_NORM_EPSILON,
        scalar_reduction="anchor sum of neighbor mean squared errors; include self",
        surrogate_backward="-(rank(scores)-rank(scores+lambda*upstream))/(lambda+1e-8)",
        backward_is_true_derivative=False,
        duplicate_selection="sorted exact-label groups only when duplicates occur; one independent random.Random.choice per group; otherwise preserve batch order",
        loss_scale_adaptation="caller calibrates gamma=.1*Gm/Gr and lambda_eff=2/gamma on its training prefix, without parameter updates",
        modifications=["float64 retention", "row vectorization preserving reduction and upstream gradient", "explicit stable tie policy", "external frozen independent duplicate RNG", "unchanged positive MLP hidden extraction", "caller training-only reciprocal gamma/lambda calibration"],
        physical_chemical_constraint=False, output_clipping=False, new_data=False,
    )
