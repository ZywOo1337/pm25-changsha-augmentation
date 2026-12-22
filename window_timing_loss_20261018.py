"""Exact five-point shape/time supervision, with an independent NumPy oracle.

Reference: Le Guen & Thome, DILATE (NeurIPS 2019), author's implementation
https://github.com/vincent-leguen/DILATE/blob/master/loss/dilate_loss.py

This is an explicit short-window adaptation, not a claim to reproduce the
author's complete forecasting experiment.  All 321 monotone paths from (0, 0)
to (4, 4), using steps (1, 0), (0, 1), and (1, 1), are enumerated.  For each
path, cost is the sum of squared prediction/target distances on visited cells.
The Gibbs distribution has probability proportional to exp(-cost/gamma).
The shape term is its soft-DTW free energy divided by K.  The temporal term
is expected sum((i-j)**2) on visited cells divided by K**2.  Both terms are
averaged over windows.  In particular, the author's temporal batch SUM is
replaced by a batch MEAN, and shape/K is an additional scaling adaptation.
The free energy is not a nonnegative divergence: it can be negative.

The companion slope loss is mean squared first-difference error.  Each
window supplies supervised training labels only; these functions neither
construct inference features nor shift predictions.  Inputs are normalized
concentrations.  Callers must choose and freeze external loss coefficients.

No source dataset, model, optimizer, or checkpoint is read or created here.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


K = 5
GAMMA = .01
ALPHA = .5


@lru_cache(maxsize=1)
def path_basis():
    """Deterministic DFS path occupancy [321, 5, 5], immutable float64."""
    paths = []

    def visit(i, j, occupied):
        occupied = occupied + ((i, j),)
        if i == K - 1 and j == K - 1:
            paths.append(occupied)
            return
        for di, dj in ((1, 0), (0, 1), (1, 1)):
            if i + di < K and j + dj < K:
                visit(i + di, j + dj, occupied)

    visit(0, 0, ())
    basis = np.zeros((len(paths), K, K), dtype=np.float64)
    for n, path in enumerate(paths):
        for i, j in path:
            basis[n, i, j] = 1.
    assert basis.shape == (321, K, K)
    assert len({b.tobytes() for b in basis}) == 321
    basis.setflags(write=False)
    return basis


@lru_cache(maxsize=4)
def _torch_basis(device_type, device_index):
    device = torch.device(device_type, device_index)
    basis = torch.tensor(path_basis().copy(), dtype=torch.float64, device=device)
    grid = torch.arange(K, dtype=torch.float64, device=device)
    omega = (grid[:, None] - grid[None, :]).square()
    displacement = (basis * omega).sum(dim=(1, 2)) / (K * K)
    return basis, displacement


def _check_torch(pred, target):
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError('pred and target must be torch.Tensor')
    if pred.ndim != 2 or pred.shape != target.shape or pred.shape[1] != K or not len(pred):
        raise ValueError('Aligned nonempty [batch, 5] tensors are required')
    if pred.dtype != torch.float64 or target.dtype != torch.float64:
        raise TypeError('Exact-window loss requires torch.float64 tensors')
    if pred.device != target.device:
        raise ValueError('pred and target must have the same device')


def slope_loss(pred, target):
    """Mean squared first-difference error across all windows and four slopes."""
    _check_torch(pred, target)
    return ((pred[:, 1:] - pred[:, :-1]) -
            (target[:, 1:] - target[:, :-1])).square().mean()


def dilate_parts(pred, target, gamma=GAMMA):
    """Return (mean soft-DTW free_energy / K, mean expected displacement/K²)."""
    _check_torch(pred, target)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be finite and strictly positive')
    basis, displacement = _torch_basis(pred.device.type, pred.device.index)
    distance = (pred[:, :, None] - target[:, None, :]).square()
    costs = torch.einsum('bij,pij->bp', distance, basis)
    logits = -costs / float(gamma)
    shape = (-float(gamma) * torch.logsumexp(logits, dim=1) / K).mean()
    probabilities = torch.softmax(logits, dim=1)
    time = (probabilities * displacement[None, :]).sum(dim=1).mean()
    return shape, time


def dilate_loss(pred, target, alpha=ALPHA, gamma=GAMMA):
    """Return alpha*shape + (1-alpha)*time; external weight is caller-owned."""
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha must lie in [0, 1]')
    shape, time = dilate_parts(pred, target, gamma=gamma)
    return float(alpha) * shape + (1. - float(alpha)) * time


@lru_cache(maxsize=1)
def _numpy_paths_dp():
    """Independent forward dynamic-programming construction for the oracle.

    No recursion, DFS path list, or Torch path basis is used in this function.
    Each grid location accumulates tuple paths from its valid predecessors.
    """
    grid = [[[] for _ in range(K)] for _ in range(K)]
    grid[0][0] = [((0, 0),)]
    for i in range(K):
        for j in range(K):
            if i == 0 and j == 0:
                continue
            for pi, pj in ((i - 1, j), (i, j - 1), (i - 1, j - 1)):
                if pi >= 0 and pj >= 0:
                    grid[i][j].extend(path + ((i, j),) for path in grid[pi][pj])
    paths = tuple(grid[-1][-1])
    assert len(paths) == 321 and len(set(paths)) == 321
    return paths


def numpy_components_and_grad(pred, target, gamma=GAMMA):
    """Independent scalar components and closed-form gradients w.r.t. pred.

    Result fields: slope, shape, time (Python floats) and d_slope, d_shape,
    d_time (float64 [batch, 5] arrays).  Each gradient includes division by
    batch size.  If L=ls*slope+ld*(alpha*shape+(1-alpha)*time), its output
    gradient is ls*d_slope+ld*(alpha*d_shape+(1-alpha)*d_time).

    The temporal derivative is -Cov(path_displacement, d(path_cost)/dp)/gamma.
    Paths are built by a second, independent DP implementation.  This oracle
    invokes neither Torch autograd nor a model or optimizer.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.ndim != 2 or pred.shape != target.shape or pred.shape[1] != K or not len(pred):
        raise ValueError('Aligned nonempty [batch, 5] arrays are required')
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be finite and strictly positive')
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError('pred and target must be finite')
    batch = len(pred)
    error = np.diff(pred, axis=1) - np.diff(target, axis=1)
    slope = float(np.mean(error * error))
    d_slope = np.zeros_like(pred)
    derivative = 2. * error / (batch * (K - 1))
    d_slope[:, :-1] -= derivative
    d_slope[:, 1:] += derivative
    d_shape = np.zeros_like(pred)
    d_time = np.zeros_like(pred)
    shape_values, time_values = [], []
    paths = _numpy_paths_dp()
    temporal = np.array([sum((i - j)**2 for i, j in path) / (K * K)
                         for path in paths], dtype=np.float64)
    for n in range(batch):
        costs = np.zeros(len(paths), dtype=np.float64)
        cost_grad = np.zeros((len(paths), K), dtype=np.float64)
        for p, path in enumerate(paths):
            for i, j in path:
                difference = pred[n, i] - target[n, j]
                costs[p] += difference * difference
                cost_grad[p, i] += 2. * difference
        # Stable elementary log-sum-exp and probability normalization.
        logits = -costs / float(gamma)
        maximum = float(np.max(logits))
        exponential = np.exp(logits - maximum)
        probability = exponential / np.sum(exponential)
        free_energy = -float(gamma) * (maximum + np.log(np.sum(exponential)))
        expected_grad = probability @ cost_grad
        expected_time = float(probability @ temporal)
        d_shape[n] = expected_grad / (batch * K)
        d_time[n] = -(probability @ (temporal[:, None] * cost_grad) -
                      expected_time * expected_grad) / (batch * float(gamma))
        shape_values.append(free_energy / K)
        time_values.append(expected_time)
    return dict(slope=slope, shape=float(np.mean(shape_values)),
                time=float(np.mean(time_values)), d_slope=d_slope,
                d_shape=d_shape, d_time=d_time,
                dslope_dpred=d_slope, dshape_dpred=d_shape, dtime_dpred=d_time)


def synthetic_check():
    """Exact path-set, Torch, finite-difference and shifted-peak smoke checks."""
    target = np.array([[0., .1, .9, .1, 0.],
                       [.1, .2, .8, .2, .1],
                       [.3, .3, .3, .3, .3]], dtype=np.float64)
    predicted = np.array([[0., 0., .1, .9, .1],
                          [.1, .3, .6, .4, .1],
                          [.2, .3, .4, .3, .2]], dtype=np.float64)
    # Verify both completely separately enumerated path sets.
    dp_basis = []
    for path in _numpy_paths_dp():
        occupancy = np.zeros((K, K), dtype=np.float64)
        for i, j in path:
            occupancy[i, j] = 1.
        dp_basis.append(occupancy.tobytes())
    assert set(dp_basis) == {p.tobytes() for p in path_basis()}
    oracle = numpy_components_and_grad(predicted, target)
    p = torch.tensor(predicted, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(target, dtype=torch.float64)
    shape, time = dilate_parts(p, y)
    components = dict(slope=slope_loss(p, y), shape=shape, time=time)
    errors = {}
    finite_difference_errors = {}
    epsilon = 1e-6
    for name, value in components.items():
        derivative = torch.autograd.grad(value, p, retain_graph=True)[0].detach().numpy()
        np.testing.assert_allclose(float(value.detach()), oracle[name], rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(derivative, oracle['d_' + name], rtol=2e-10, atol=2e-13)
        errors[name] = float(np.max(np.abs(derivative - oracle['d_' + name])))
        numerical = np.empty_like(predicted)
        for index in np.ndindex(predicted.shape):
            plus, minus = predicted.copy(), predicted.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            numerical[index] = (numpy_components_and_grad(plus, target)[name] -
                                numpy_components_and_grad(minus, target)[name]) / (2 * epsilon)
        np.testing.assert_allclose(numerical, oracle['d_' + name], rtol=3e-6, atol=5e-9)
        finite_difference_errors[name] = float(np.max(np.abs(numerical - oracle['d_' + name])))
    peak = np.array([[0., .1, .9, .1, 0.]])
    early = np.array([[.1, .9, .1, 0., 0.]])
    late = np.array([[0., 0., .1, .9, .1]])
    behavior = {name: {key: float(value) for key, value in
                       numpy_components_and_grad(curve, peak).items()
                       if key in ('slope', 'shape', 'time')}
                for name, curve in [('aligned', peak), ('early', early), ('late', late)]}
    assert behavior['early']['time'] > behavior['aligned']['time']
    assert behavior['late']['time'] > behavior['aligned']['time']
    assert behavior['early']['slope'] > behavior['aligned']['slope']
    assert behavior['late']['slope'] > behavior['aligned']['slope']
    np.testing.assert_allclose(behavior['early']['time'], behavior['late']['time'], atol=1e-14)
    # Check the intended coefficients as well as separate components.
    combined = .25 * components['slope'] + .02 * (.5 * shape + .5 * time)
    combined_grad = torch.autograd.grad(combined, p)[0].detach().numpy()
    expected = .25 * oracle['d_slope'] + .01 * oracle['d_shape'] + .01 * oracle['d_time']
    np.testing.assert_allclose(combined_grad, expected, rtol=2e-10, atol=2e-13)
    return dict(passed=True, synthetic_only=True, model_fits=0, optimizer_steps=0,
                path_count=321, window_length=K, gamma=GAMMA, alpha=ALPHA,
                independent_path_sets_equal=True, shape_divisor=K,
                temporal_divisor=K*K, both_components_batch_mean=True,
                numpy_torch_gradient_max_abs=errors,
                central_finite_difference_epsilon=epsilon,
                finite_difference_max_abs=finite_difference_errors,
                combined_gradient_max_abs=float(np.max(np.abs(combined_grad - expected))),
                shifted_peak_behavior=behavior,
                module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def self_check():
    """Public zero-fit checker, equivalent to synthetic_check()."""
    return synthetic_check()


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps(synthetic_check(), ensure_ascii=False, indent=2))
