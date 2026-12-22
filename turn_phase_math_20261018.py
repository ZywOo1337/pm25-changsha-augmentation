"""Independent NumPy forward and VJP for the turn-phase auxiliary head.

The concentration function is the unchanged SequenceContextMLP function. A
five-class linear head reads the second ReLU representation. Its weighted
cross-entropy derivative joins the concentration derivative at that shared
representation. Synthetic endpoint rows have only concentration loss.

No Torch operation is used by forward/composite. The optional synthetic check
defines a separate Torch model locally and reads no experiment data or weights.
"""
from __future__ import annotations

import numpy as np

from sequence_context_math_20261018 import causal_conv, causal_conv_vjp


PARAMETERS = (
    "layers.0.weight", "layers.0.bias", "layers.2.weight", "layers.2.bias",
    "layers.4.weight", "layers.4.bias", "delta.weight", "conv_a.weight",
    "conv_a.bias", "conv_b.weight", "conv_b.bias", "context_head.weight",
    "phase_head.weight", "phase_head.bias",
)


def _array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _forward_cache(x, context, state):
    s = {name: _array(value) for name, value in state.items()}
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 46:
        raise ValueError("Expected endpoint features with shape [batch,46].")
    first = (x[:, :26] @ s["layers.0.weight"].T + s["layers.0.bias"]
             + x[:, 26:] @ s["delta.weight"].T)
    cache = {"x": x, "context": None}
    if context is not None:
        context = np.asarray(context, dtype=np.float64)
        if context.shape != (len(x), 42, 7):
            raise ValueError("Expected context with shape [batch,42,7].")
        za = causal_conv(context, s["conv_a.weight"], s["conv_a.bias"], 1)
        ha = np.maximum(za, 0)
        zb = causal_conv(ha, s["conv_b.weight"], s["conv_b.bias"], 2)
        hb = np.maximum(zb, 0)
        first += hb[:, :, -1] @ s["context_head.weight"].T
        cache.update(context=context, za=za, ha=ha, zb=zb, hb=hb)
    h1 = np.maximum(first, 0)
    second = h1 @ s["layers.2.weight"].T + s["layers.2.bias"]
    h2 = np.maximum(second, 0)
    z = ((h2 @ s["layers.4.weight"].T + s["layers.4.bias"])[:, 0]
         + float(s["offset"]))
    span = float(s["y_span"])
    if span <= 0:
        raise ValueError("y_span must be positive.")
    raw = span * np.logaddexp(z, 0)
    normalized = (raw - float(s["y_min"])) / span
    logits = h2 @ s["phase_head.weight"].T + s["phase_head.bias"]
    cache.update(s=s, first=first, h1=h1, second=second, h2=h2, z=z)
    return normalized, raw, logits, cache


def forward(x, context, state):
    """Return normalized concentration, raw concentration, and five logits."""
    normalized, raw, logits, _ = _forward_cache(x, context, state)
    return normalized, raw, logits


def _vjp(cache, normalized_derivative, logits_derivative):
    s, x, h1, h2 = (cache[key] for key in ("s", "x", "h1", "h2"))
    derivative = np.asarray(normalized_derivative, dtype=np.float64)
    dlogits = np.asarray(logits_derivative, dtype=np.float64)
    if derivative.shape != (len(x),) or dlogits.shape != (len(x), 5):
        raise ValueError("Expected concentration [batch] and logits [batch,5] VJPs.")
    d3 = (derivative * np.exp(-np.logaddexp(0, -cache["z"])))[:, None]
    # Add both loss pathways before the shared second ReLU derivative.
    dh2 = d3 @ s["layers.4.weight"] + dlogits @ s["phase_head.weight"]
    d2 = dh2 * (cache["second"] > 0)
    d1 = (d2 @ s["layers.2.weight"]) * (cache["first"] > 0)
    gradients = {}
    for name, d, h in (("layers.0", d1, x[:, :26]),
                       ("layers.2", d2, h1), ("layers.4", d3, h2),
                       ("phase_head", dlogits, h2)):
        gradients[name + ".weight"] = d.T @ h
        gradients[name + ".bias"] = d.sum(axis=0)
    gradients["delta.weight"] = d1.T @ x[:, 26:]
    if cache["context"] is None:
        for name in ("conv_a.weight", "conv_a.bias", "conv_b.weight",
                     "conv_b.bias", "context_head.weight"):
            gradients[name] = np.zeros_like(s[name])
    else:
        gradients["context_head.weight"] = d1.T @ cache["hb"][:, :, -1]
        dhb = np.zeros_like(cache["hb"])
        dhb[:, :, -1] = d1 @ s["context_head.weight"]
        dha, dwb, dbb = causal_conv_vjp(cache["ha"], s["conv_b.weight"],
                                       dhb * (cache["zb"] > 0), 2)
        _, dwa, dba = causal_conv_vjp(cache["context"], s["conv_a.weight"],
                                    dha * (cache["za"] > 0), 1)
        gradients.update({"conv_a.weight": dwa, "conv_a.bias": dba,
                          "conv_b.weight": dwb, "conv_b.bias": dbb})
    if set(gradients) != set(PARAMETERS):
        raise AssertionError("Unexpected trainable state coverage.")
    return gradients


def composite(rx, rc, ry, ax, ac, ay, labels, valid, class_weights, lam, state):
    """Return point MSE, weighted real-only CE, total loss, and all gradients.

    Real rows have point weight 1 and auxiliary rows weight 0.1. Their combined
    MSE denominator is ``len(real) + 0.1 * len(aux)``. The phase denominator is
    the sum of class weights over valid real labels in this minibatch. An empty
    valid set has CE 0 and exactly zero phase derivative. Labels on invalid
    rows need not be valid class IDs. ``lam`` multiplies CE only.
    """
    ry, ay = np.asarray(ry, dtype=np.float64), np.asarray(ay, dtype=np.float64)
    labels, valid = np.asarray(labels), np.asarray(valid, dtype=bool)
    class_weights = np.asarray(class_weights, dtype=np.float64)
    if (ry.shape != (len(rx),) or ay.shape != (len(ax),)
            or labels.shape != (len(rx),) or valid.shape != (len(rx),)):
        raise ValueError("Targets, real labels, and masks must match their batches.")
    if (class_weights.shape != (5,) or not np.isfinite(class_weights).all()
            or (class_weights <= 0).any()):
        raise ValueError("Pass five finite, positive class weights.")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and nonnegative.")
    active_labels = labels[valid]
    if (not np.equal(active_labels, np.floor(active_labels)).all()
            or (active_labels < 0).any() or (active_labels >= 5).any()):
        raise ValueError("Valid real labels must be integer class IDs 0..4.")
    active_labels = active_labels.astype(np.int64)
    rpred, _, rlogits, rcache = _forward_cache(rx, rc, state)
    apred, _, alogits, acache = _forward_cache(ax, ac, state)
    denominator = len(rx) + 0.1 * len(ax)
    if denominator <= 0:
        raise ValueError("At least one point-loss row is required.")
    point = float((np.sum((rpred - ry) ** 2)
                   + 0.1 * np.sum((apred - ay) ** 2)) / denominator)
    dlogits = np.zeros_like(rlogits)
    ce = 0.0
    if valid.any():
        values = rlogits[valid]
        shifted = values - np.max(values, axis=1, keepdims=True)
        logprob = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        weights = class_weights[active_labels]
        ce_denominator = weights.sum()
        ce = float(-np.dot(weights, logprob[np.arange(len(weights)), active_labels])
                   / ce_denominator)
        local_derivative = np.exp(logprob)
        local_derivative[np.arange(len(weights)), active_labels] -= 1
        dlogits[valid] = lam * weights[:, None] * local_derivative / ce_denominator
    real_gradients = _vjp(rcache, 2 * (rpred - ry) / denominator, dlogits)
    aux_gradients = _vjp(acache, 0.2 * (apred - ay) / denominator,
                         np.zeros_like(alogits))
    gradients = {name: real_gradients[name] + aux_gradients[name] for name in PARAMETERS}
    return point, ce, point + float(lam) * ce, gradients


def self_check():
    """Check all gradients and finite differences on synthetic arrays only."""
    import hashlib
    from pathlib import Path
    import sklearn  # Initialize the compatible local runtime before Torch.
    import torch
    from torch import nn
    from torch.nn import functional as F

    class SyntheticModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(26, 64, dtype=torch.float64),
                                        nn.ReLU(), nn.Linear(64, 32, dtype=torch.float64),
                                        nn.ReLU(), nn.Linear(32, 1, dtype=torch.float64))
            self.delta = nn.Linear(20, 64, bias=False, dtype=torch.float64)
            self.conv_a = nn.Conv1d(42, 16, 3, dtype=torch.float64)
            self.conv_b = nn.Conv1d(16, 16, 3, dilation=2, dtype=torch.float64)
            self.context_head = nn.Linear(16, 64, bias=False, dtype=torch.float64)
            self.phase_head = nn.Linear(32, 5, dtype=torch.float64)
            self.register_buffer("y_min", torch.tensor(2., dtype=torch.float64))
            self.register_buffer("y_span", torch.tensor(198., dtype=torch.float64))
            self.register_buffer("offset", torch.tensor(-1.1, dtype=torch.float64))

        def forward(self, x, context):
            first = self.layers[0](x[:, :26]) + self.delta(x[:, 26:])
            if context is not None:
                a = torch.relu(self.conv_a(F.pad(context, (2, 0))))
                b = torch.relu(self.conv_b(F.pad(a, (4, 0))))
                first = first + self.context_head(b[:, :, -1])
            h2 = self.layers[3](self.layers[2](torch.relu(first)))
            raw = self.y_span * F.softplus(self.layers[4](h2).squeeze(-1) + self.offset)
            return (raw - self.y_min) / self.y_span, raw, self.phase_head(h2)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(181019)
    rng = np.random.default_rng(181019)
    model = SyntheticModel()
    rx, ax = rng.normal(size=(7, 46)), rng.normal(size=(3, 46))
    rc, ac = rng.normal(size=(7, 42, 7)), rng.normal(size=(3, 42, 7))
    ry, ay = rng.uniform(0, 1, 7), rng.uniform(0, 1, 3)
    labels = np.array([0, 1, 2, 3, 4, 1, -1], dtype=np.int64)
    valid = np.array([True, True, True, True, True, True, False])
    class_weights = 1 / np.sqrt(np.array([80., 30., 12., 9., 6.]))
    lam = 0.037
    rx_t, ax_t, rc_t, ac_t = map(torch.from_numpy, (rx, ax, rc, ac))
    ry_t, ay_t = torch.from_numpy(ry), torch.from_numpy(ay)
    valid_t, labels_t = torch.from_numpy(valid), torch.from_numpy(labels)
    cw_t = torch.from_numpy(class_weights)
    max_gradient_error = 0.
    forward_errors, objective_errors = {}, {}
    nonzero_context_checked = False
    final_state, final_gradients = None, None
    for mode in ("zero_context_head", "nonzero_context_head", "without_context"):
        with torch.no_grad():
            if mode == "zero_context_head":
                model.context_head.weight.zero_()
            else:
                model.context_head.weight.copy_(torch.from_numpy(rng.normal(0, .1, (64, 16))))
        rctx_t, actx_t = (None, None) if mode == "without_context" else (rc_t, ac_t)
        rctx, actx = (None, None) if mode == "without_context" else (rc, ac)
        model.zero_grad(set_to_none=True)
        rnorm, rraw, rlogits = model(rx_t, rctx_t)
        anorm, _, _ = model(ax_t, actx_t)
        point = (((rnorm - ry_t) ** 2).sum() + .1 * ((anorm - ay_t) ** 2).sum()) / 7.3
        ce = F.cross_entropy(rlogits[valid_t], labels_t[valid_t], weight=cw_t)
        total = point + lam * ce
        total.backward()
        state = {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}
        np_point, np_ce, np_total, gradients = composite(
            rx, rctx, ry, ax, actx, ay, labels, valid, class_weights, lam, state)
        objective_errors[mode] = max(abs(np_point - float(point.detach())),
                                     abs(np_ce - float(ce.detach())),
                                     abs(np_total - float(total.detach())))
        np.testing.assert_allclose([np_point, np_ce, np_total],
                                   [float(point.detach()), float(ce.detach()), float(total.detach())],
                                   atol=2e-15, rtol=2e-14)
        actual = forward(rx, rctx, state)
        forward_errors[mode] = max(float(np.max(abs(a - b.detach().numpy())))
                                   for a, b in zip(actual, (rnorm, rraw, rlogits)))
        for a, b in zip(actual, (rnorm, rraw, rlogits)):
            np.testing.assert_allclose(a, b.detach().numpy(), atol=2e-12, rtol=2e-13)
        assert set(gradients) == {name for name, _ in model.named_parameters()}
        for name, parameter in model.named_parameters():
            expected = (np.zeros_like(gradients[name]) if parameter.grad is None
                        else parameter.grad.detach().numpy())
            np.testing.assert_allclose(gradients[name], expected, atol=2e-12, rtol=2e-10)
            max_gradient_error = max(max_gradient_error,
                                     float(np.max(abs(gradients[name] - expected))))
        if mode == "nonzero_context_head":
            for name in PARAMETERS:
                assert np.max(abs(gradients[name])) > 1e-10, ("Unexercised gradient", name)
            nonzero_context_checked = True
            final_state, final_gradients = state, gradients
    finite_errors = {}
    eps = 1e-6
    for name in ("phase_head.weight", "phase_head.bias", "layers.2.weight",
                 "context_head.weight", "conv_a.weight", "conv_b.weight", "delta.weight"):
        index = np.unravel_index(np.argmax(abs(final_gradients[name])), final_gradients[name].shape)
        original = final_state[name][index]
        final_state[name][index] = original + eps
        plus = composite(rx, rc, ry, ax, ac, ay, labels, valid, class_weights, lam, final_state)[2]
        final_state[name][index] = original - eps
        minus = composite(rx, rc, ry, ax, ac, ay, labels, valid, class_weights, lam, final_state)[2]
        final_state[name][index] = original
        fd = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(fd, final_gradients[name][index], atol=2e-9, rtol=2e-6)
        finite_errors[name] = float(abs(fd - final_gradients[name][index]))
    empty = composite(rx, rc, ry, ax, ac, ay, np.full(7, -1), np.zeros(7, dtype=bool),
                      class_weights, lam, final_state)
    assert empty[1] == 0.0 and empty[2] == empty[0]
    for name in ("phase_head.weight", "phase_head.bias"):
        assert np.count_nonzero(empty[3][name]) == 0
    zero_lam = composite(rx, rc, ry, ax, ac, ay, labels, valid, class_weights, 0., final_state)
    for name in PARAMETERS:
        np.testing.assert_array_equal(zero_lam[3][name], empty[3][name])
    # The final invalid real row may carry arbitrary labels without affecting CE or gradients.
    changed_labels = labels.copy()
    changed_labels[-1] = 999
    changed = composite(rx, rc, ry, ax, ac, ay, changed_labels, valid, class_weights, lam, final_state)
    original = composite(rx, rc, ry, ax, ac, ay, labels, valid, class_weights, lam, final_state)
    for a, b in zip(changed[:3], original[:3]):
        assert a == b
    for name in PARAMETERS:
        np.testing.assert_array_equal(changed[3][name], original[3][name])
    # Pure phase loss must reach shared h2 layers, and no synthetic label path exists.
    phase_only_shared = original[3]["layers.2.weight"] - zero_lam[3]["layers.2.weight"]
    assert np.max(abs(phase_only_shared)) > 1e-8
    source_hashes = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                     for path in (__file__, __import__("sequence_context_math_20261018").__file__)}
    return dict(passed=True, model_fits=0, optimizer_steps=0, real_data_reads=0,
                synthetic_real_batch=7, synthetic_aux_batch=3, phase_valid_real_rows=6,
                all_parameter_gradients_checked=True, context_zero_and_nonzero_checked=True,
                absent_context_checked=True, nonzero_context_all_gradients_exercised=nonzero_context_checked,
                max_numpy_autograd_gradient_error=max_gradient_error,
                forward_max_abs_errors=forward_errors, objective_max_abs_errors=objective_errors,
                finite_difference_errors=finite_errors, empty_phase_returns_zero=True,
                invalid_label_ignored=True, zero_lambda_equals_point_only=True,
                phase_gradient_reaches_shared_layers=True, auxiliary_rows_phase_supervised=False,
                source_hashes=source_hashes)


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), ensure_ascii=False, indent=2))
