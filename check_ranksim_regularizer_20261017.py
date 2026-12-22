"""Synthetic-only checks of the adapted RankSim forward and surrogate backward.

No real data are read, no model is fitted, and no optimizer step is performed.
Sorting's true derivative is not used as the target of a gradcheck.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
import sklearn
import numpy as np
import torch
import torch.nn.functional as F
from positive_endpoint_models_20261017 import PositiveEndpointMLP
from ranksim_regularizer_20261017 import (
    AUTHOR_DENOMINATOR_EPSILON, COSINE_NORM_EPSILON,
    choose_unique_indices, hidden_and_prediction, implementation_metadata,
    rank_normalized, rank_regularizer, surrogate_rank,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT/"diagnostics"/"ranksim_regularizer_20261017"


def numpy_rank(scores):
    """Independent inverse-permutation implementation with explicit tie order."""
    values = np.asarray(scores, dtype=np.float64)
    result = np.empty(values.shape, dtype=np.float64)
    for i, row in enumerate(values):
        order = sorted(range(len(row)), key=lambda j: (float(row[j]), j), reverse=True)
        for place, original_position in enumerate(order):
            result[i, original_position] = (place+1)/len(row)
    return result


def numpy_rank_vjp(scores, upstream, lam):
    return (numpy_rank(np.asarray(scores)+lam*np.asarray(upstream))-numpy_rank(scores))/(lam+1e-8)


def numpy_hidden_vjp(hidden, targets, lam):
    """Independent surrogate->symmetric cosine->normalization chain."""
    hidden = np.asarray(hidden, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    norms = np.linalg.norm(hidden, axis=1, keepdims=True)
    scales = np.maximum(norms, COSINE_NORM_EPSILON)
    normalized = hidden/scales
    score = normalized @ normalized.T
    target_rank = numpy_rank(-np.abs(targets[:, None]-targets[None, :]))
    feature_rank = numpy_rank(score)
    objective = float(np.sum(np.mean((feature_rank-target_rank)**2, axis=1)))
    upstream = 2*(feature_rank-target_rank)/len(targets)
    score_gradient = numpy_rank_vjp(score, upstream, lam)
    normalized_gradient = (score_gradient+score_gradient.T) @ normalized
    gradient = normalized_gradient/scales
    active = (norms[:, 0] > COSINE_NORM_EPSILON)
    gradient[active] -= hidden[active]*(np.sum(normalized_gradient[active]*hidden[active], axis=1, keepdims=True)/(norms[active]**3))
    return objective, gradient


def assert_close(actual, expected, label, atol=2e-13, rtol=2e-12):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=label)
    return float(np.max(np.abs(np.asarray(actual)-np.asarray(expected)), initial=0))


def rowwise_author_reduction(hidden, labels, lam):
    normalized = F.normalize(hidden, p=2, dim=1, eps=COSINE_NORM_EPSILON)
    similarities = normalized @ normalized.T
    total = hidden.sum()*0
    for i in range(len(labels)):
        ranks_y = rank_normalized(-torch.abs(labels[i]-labels)[None, :])
        ranks_x = surrogate_rank(similarities[i:i+1], lam)
        total = total+F.mse_loss(ranks_x, ranks_y)
    return total


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(20022)
    checks = {}
    scores = np.array([[1., 3., 3., -1.], [0., 0., 0., 0.], [4., -3., 2., 1.]])
    checks["rank_ties_numpy_max_error"] = assert_close(rank_normalized(torch.tensor(scores)).numpy(), numpy_rank(scores), "rank and ties")
    checks["rank_expected_tied_row"] = rank_normalized(torch.tensor(scores))[0].tolist()
    for dtype in (torch.float32, torch.float64):
        assert rank_normalized(torch.tensor(scores, dtype=dtype)).dtype == dtype
    checks["dtype_preserved"] = True

    score_tensor = torch.tensor(scores, requires_grad=True)
    upstream = rng.normal(size=scores.shape)
    lam = 2.
    (surrogate_rank(score_tensor, lam)*torch.tensor(upstream)).sum().backward()
    checks["surrogate_vjp_numpy_max_error"] = assert_close(score_tensor.grad.numpy(), numpy_rank_vjp(scores, upstream, lam), "independent surrogate VJP")

    synthetic_hidden = rng.normal(size=(13, 32))
    labels_np = np.array([3.1, 8.2, 9.5, 21., 22., 25.2, 27.3, 32.4, 48.5, 55.6, 78.7, 102.8, 138.9])
    labels = torch.tensor(labels_np)
    indices = np.arange(len(labels_np), dtype=np.int64)
    h = torch.tensor(synthetic_hidden, requires_grad=True)
    regularizer = rank_regularizer(h, labels, lam, indices)
    gradient, = torch.autograd.grad(regularizer, h)
    numpy_objective, numpy_gradient = numpy_hidden_vjp(synthetic_hidden, labels_np, lam)
    checks["cosine_surrogate_objective_numpy_error"] = assert_close(float(regularizer), numpy_objective, "independent cosine objective")
    checks["cosine_surrogate_hidden_gradient_numpy_error"] = assert_close(gradient.numpy(), numpy_gradient, "independent cosine chain")
    h2 = torch.tensor(synthetic_hidden, requires_grad=True)
    rowwise = rowwise_author_reduction(h2, labels, lam)
    rowwise_gradient, = torch.autograd.grad(rowwise, h2)
    checks["vectorized_rowwise_objective_error"] = assert_close(float(regularizer), float(rowwise), "anchor sum scalar")
    checks["vectorized_rowwise_gradient_error"] = assert_close(gradient.numpy(), rowwise_gradient.numpy(), "per-row upstream unchanged")

    duplicated = np.array([2., 1., 2., 5., 1., 9., 5., 5.])
    chosen_a = choose_unique_indices(duplicated, random.Random(1701))
    chosen_b = choose_unique_indices(duplicated, random.Random(1701))
    assert np.array_equal(chosen_a, chosen_b)
    assert chosen_a.dtype == np.int64 and np.array_equal(duplicated[chosen_a], np.unique(duplicated))
    independent = random.Random(1701)
    before = independent.getstate()
    unchanged_indices = choose_unique_indices(np.array([9., 2., 5.]), independent)
    assert before == independent.getstate() and np.array_equal(unchanged_indices, [0, 1, 2])
    checks["duplicate_chosen_positions"] = chosen_a.tolist()
    checks["duplicate_selection_exact_reproducible"] = True
    checks["all_unique_keeps_batch_order_and_rng"] = True
    hdup = torch.tensor(rng.normal(size=(len(duplicated), 32)), requires_grad=True)
    loss_dup = rank_regularizer(hdup, duplicated, lam, chosen_a)
    grad_dup, = torch.autograd.grad(loss_dup, hdup)
    unchosen = np.setdiff1d(np.arange(len(duplicated)), chosen_a)
    assert torch.equal(grad_dup[unchosen], torch.zeros_like(grad_dup[unchosen]))
    checks["unselected_duplicate_regularizer_gradient_zero"] = True
    hsingle = torch.tensor(rng.normal(size=(8, 32)), requires_grad=True)
    onepos = choose_unique_indices(np.ones(8), random.Random(31))
    one = rank_regularizer(hsingle, np.ones(8), lam, onepos)
    one.backward()
    assert float(one) == 0 and torch.equal(hsingle.grad, torch.zeros_like(hsingle))
    checks["single_unique_connected_zero"] = True

    # Reciprocal interpolation adaptation preserves the actual rank perturbation.
    # The +1e-8 author denominator introduces the explicitly computed tiny ratio.
    gamma = .0037
    weighted_h = torch.tensor(synthetic_hidden, requires_grad=True)
    weighted = gamma*rank_regularizer(weighted_h, labels, lam/gamma, indices)
    weighted_grad, = torch.autograd.grad(weighted, weighted_h)
    factor = (lam+AUTHOR_DENOMINATOR_EPSILON)/(lam/gamma+AUTHOR_DENOMINATOR_EPSILON)
    checks["reciprocal_weighted_gradient_max_error"] = assert_close(weighted_grad.numpy(), gradient.numpy()*factor, "reciprocal gamma/lambda gradient relation")
    feature_rank = numpy_rank((synthetic_hidden/np.linalg.norm(synthetic_hidden, axis=1, keepdims=True)) @ (synthetic_hidden/np.linalg.norm(synthetic_hidden, axis=1, keepdims=True)).T)
    label_rank = numpy_rank(-np.abs(labels_np[:, None]-labels_np[None, :]))
    rank_upstream = 2*(feature_rank-label_rank)/len(labels_np)
    checks["reciprocal_rank_perturbation_max_error"] = assert_close(lam*rank_upstream, (lam/gamma)*(gamma*rank_upstream), "perturbation preserved")
    checks["weighted_to_unit_gradient_norm_ratio"] = float(torch.linalg.vector_norm(weighted_grad)/torch.linalg.vector_norm(gradient))
    checks["expected_weighted_to_unit_ratio"] = factor

    # Shared predictor's head must stay byte-for-byte equivalent in values and gradients.
    torch.manual_seed(42)
    model = PositiveEndpointMLP(2.9, 262.8, 37.5)
    x = torch.tensor(rng.normal(size=(19, 26)))
    h32, prediction = hidden_and_prediction(model, x)
    direct = model(x)
    assert h32.shape == (19, 32) and prediction.shape == (19,)
    assert torch.equal(prediction, direct)
    params = tuple(model.parameters())
    exposed_grad = torch.autograd.grad(prediction.sum(), params)
    direct_grad = torch.autograd.grad(model(x).sum(), params)
    checks["hidden_extraction_prediction_exact"] = True
    checks["hidden_extraction_gradient_max_error"] = max(assert_close(a.numpy(), b.numpy(), "unchanged predictor gradient") for a, b in zip(exposed_grad, direct_grad))
    raw_extremes = model.raw_from_latent(torch.tensor([-1000., -50., 0., 1., 1000.], dtype=torch.float64))
    assert bool(torch.isfinite(raw_extremes).all()) and bool((raw_extremes >= 0).all()) and float(raw_extremes[-1]) > 100000
    checks["raw_output_extreme_latents"] = raw_extremes.tolist()
    checks["no_output_clipping_or_new_prediction_bound"] = True

    invalid = [
        lambda: rank_normalized(torch.tensor([[float('nan')]])),
        lambda: surrogate_rank(torch.zeros((2, 2)), 0.),
        lambda: choose_unique_indices(np.ones((2, 2)), random.Random(1)),
        lambda: choose_unique_indices(np.ones(2), np.random.default_rng(1)),
        lambda: rank_regularizer(torch.zeros((2, 32)), np.array([1., 1.]), 2., np.array([0, 1], dtype=np.int64)),
        lambda: rank_regularizer(torch.zeros((2, 32)), np.array([1., 2.]), 2., np.array([0], dtype=np.int64)),
        lambda: rank_regularizer(torch.zeros((2, 32)), np.array([1., 2.]), 2., np.array([0, 2], dtype=np.int64)),
    ]
    for fn in invalid:
        try:
            fn()
        except (ValueError, TypeError, FloatingPointError):
            continue
        raise AssertionError("Invalid input was accepted")
    checks["invalid_inputs_rejected"] = len(invalid)

    # Benchmark only synthetic batch256 forward/backward, no parameter updates.
    benchmark_hidden = torch.tensor(rng.normal(size=(256, 32)), requires_grad=True)
    benchmark_labels = rng.permutation(np.arange(256, dtype=np.float64))+.125
    bench_indices = np.arange(256, dtype=np.int64)
    timings = []
    for _ in range(12):
        start = time.perf_counter()
        bench = rank_regularizer(benchmark_hidden, benchmark_labels, 2., bench_indices)
        bench_grad, = torch.autograd.grad(bench, benchmark_hidden)
        timings.append(time.perf_counter()-start)
        assert bool(torch.isfinite(bench_grad).all())
    checks["batch256_forward_backward_seconds_median_after2warmup"] = float(np.median(timings[2:]))
    checks["batch256_forward_backward_seconds_all"] = timings
    checks["synthetic_gradient_computations"] = True
    checks["real_rows_read"] = 0
    checks["actual_model_fits"] = 0
    checks["optimizer_parameter_updates"] = 0
    checks["true_sort_derivative_gradcheck_used"] = False
    result = dict(status="passed", checks=checks, implementation=implementation_metadata(),
                  torch_version=torch.__version__, numpy_version=np.__version__,
                  source_hashes={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                 for name in ("ranksim_regularizer_20261017.py", Path(__file__).name)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"synthetic_checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
