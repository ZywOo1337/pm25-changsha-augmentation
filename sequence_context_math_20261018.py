"""Independent NumPy forward/VJP for SequenceContextMLP; no optimizer or fit.

Conv1d is implemented as explicit causal cross-correlation, and its reverse
pass uses NumPy contractions. No Torch autograd is used by forward or VJP.
The optional synthetic self-check compares these formulas with Torch autograd
and central finite differences, without reading any data or checkpoints.
"""
from __future__ import annotations

import numpy as np


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def causal_conv(x, weight, bias, dilation):
    """Left-padded cross-correlation preserving the input step count."""
    batch, _, steps = x.shape
    channels, _, kernel = weight.shape
    output = np.broadcast_to(bias[None, :, None], (batch, channels, steps)).copy()
    left = dilation * (kernel - 1)
    for k in range(kernel):
        indices = np.arange(steps) - left + dilation * k
        valid = indices >= 0
        output[:, :, valid] += np.einsum("oi,bit->bot", weight[:, :, k], x[:, :, indices[valid]])
    return output


def causal_conv_vjp(x, weight, derivative, dilation):
    """Return derivatives for input, kernel, and bias in Conv1d state order."""
    _, _, steps = x.shape
    kernel = weight.shape[2]
    dx = np.zeros_like(x)
    dw = np.zeros_like(weight)
    db = derivative.sum(axis=(0, 2))
    left = dilation * (kernel - 1)
    for k in range(kernel):
        indices = np.arange(steps) - left + dilation * k
        valid = indices >= 0
        part = derivative[:, :, valid]
        dw[:, :, k] = np.einsum("bot,bit->oi", part, x[:, :, indices[valid]])
        dx[:, :, indices[valid]] += np.einsum("bot,oi->bit", part, weight[:, :, k])
    return dx, dw, db


def vjp(x, context, state, derivative):
    """Return normalized output, raw output, and all trainable parameter VJPs.

    ``derivative[b]`` is dL/d(normalized output[b]); x is [B,46] and context
    is [B,42,7]. ``context=None`` evaluates the original endpoint function;
    all added branch gradients are then exactly zero.
    """
    x = np.asarray(x, dtype=np.float64)
    derivative = np.asarray(derivative, dtype=np.float64)
    s = {key: _array(value) for key, value in state.items()}
    if x.ndim != 2 or x.shape[1] != 46 or derivative.shape != (len(x),):
        raise ValueError("Pass endpoint [batch,46] and derivative [batch].")
    first = x[:, :26] @ s["layers.0.weight"].T + s["layers.0.bias"] + x[:, 26:] @ s["delta.weight"].T
    if context is not None:
        context = np.asarray(context, dtype=np.float64)
        if context.shape != (len(x), 42, 7):
            raise ValueError("Expected context [batch,42,7].")
        za = causal_conv(context, s["conv_a.weight"], s["conv_a.bias"], 1)
        ha = np.maximum(za, 0)
        zb = causal_conv(ha, s["conv_b.weight"], s["conv_b.bias"], 2)
        hb = np.maximum(zb, 0)
        first += hb[:, :, -1] @ s["context_head.weight"].T
    h1 = np.maximum(first, 0)
    second = h1 @ s["layers.2.weight"].T + s["layers.2.bias"]
    h2 = np.maximum(second, 0)
    z = (h2 @ s["layers.4.weight"].T + s["layers.4.bias"])[:, 0] + float(s["offset"])
    raw = np.logaddexp(z, 0) * float(s["y_span"])
    normalized = (raw - float(s["y_min"])) / float(s["y_span"])
    d3 = (derivative * np.exp(-np.logaddexp(0, -z)))[:, None]
    d2 = (d3 @ s["layers.4.weight"]) * (second > 0)
    d1 = (d2 @ s["layers.2.weight"]) * (first > 0)
    gradients = {}
    for name, d, h in [("layers.0", d1, x[:, :26]), ("layers.2", d2, h1), ("layers.4", d3, h2)]:
        gradients[name + ".weight"] = d.T @ h
        gradients[name + ".bias"] = d.sum(axis=0)
    gradients["delta.weight"] = d1.T @ x[:, 26:]
    if context is None:
        for name in ("conv_a.weight", "conv_a.bias", "conv_b.weight", "conv_b.bias", "context_head.weight"):
            gradients[name] = np.zeros_like(s[name])
    else:
        gradients["context_head.weight"] = d1.T @ hb[:, :, -1]
        dhb = np.zeros_like(hb)
        dhb[:, :, -1] = d1 @ s["context_head.weight"]
        dha, dwb, dbb = causal_conv_vjp(ha, s["conv_b.weight"], dhb * (zb > 0), 2)
        _, dwa, dba = causal_conv_vjp(context, s["conv_a.weight"], dha * (za > 0), 1)
        gradients.update({"conv_a.weight": dwa, "conv_a.bias": dba,
                          "conv_b.weight": dwb, "conv_b.bias": dbb})
    return normalized, raw, gradients


def positive_forward_gradient(x, context, y, weight, state):
    y, weight = np.asarray(y), np.asarray(weight)
    pred, _, _ = vjp(x, context, state, np.zeros(len(x)))
    derivative = 2 * (pred - y) * weight / weight.sum()
    pred, raw, gradients = vjp(x, context, state, derivative)
    return float(np.dot(weight, (pred - y) ** 2) / weight.sum()), pred, raw, gradients


def self_check():
    """Synthetic arithmetic checks only: zero data reads, fits and updates."""
    import hashlib
    import json
    from pathlib import Path
    import sklearn  # Initialize compatible local runtime before importing Torch.
    import torch
    from physics_delta_predictor_20261018 import EnvironmentDeltaMLP
    from sequence_context_model_20261018 import SequenceContextMLP

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(181018)
    rng = np.random.default_rng(181018)
    model = SequenceContextMLP(2., 198., 35.)
    base = EnvironmentDeltaMLP(2., 198., 35.)
    initial = model.state_dict()
    base.load_state_dict({name: initial[name] for name in base.state_dict()}, strict=True)
    x, context = rng.normal(size=(5, 46)), rng.normal(size=(5, 42, 7))
    xt, ct = torch.from_numpy(x), torch.from_numpy(context)
    with torch.no_grad():
        assert torch.equal(model(xt, ct), base(xt))
        assert torch.equal(model(xt), base(xt))
        # Perturb only steps 4..6. Earlier encodings must be unchanged.
        later = ct.clone()
        later[:, :, 4:] += torch.from_numpy(rng.normal(size=(5, 42, 3)))
        assert torch.equal(model.context_features(ct)[:, :, :4], model.context_features(later)[:, :, :4])
        model.context_head.weight.copy_(torch.from_numpy(rng.normal(0, .1, size=(64, 16))))
    derivative = rng.normal(size=5)
    scalar = (model(xt, ct) * torch.from_numpy(derivative)).sum()
    scalar.backward()
    state = {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}
    normalized, raw, gradients = vjp(x, context, state, derivative)
    max_error = 0.
    for name, param in model.named_parameters():
        np.testing.assert_allclose(gradients[name], param.grad.detach().numpy(), atol=2e-12, rtol=2e-10)
        max_error = max(max_error, float(np.max(abs(gradients[name] - param.grad.detach().numpy()))))
    assert set(gradients) == {name for name, _ in model.named_parameters()}
    for name in ("conv_a.weight", "conv_a.bias", "conv_b.weight", "conv_b.bias", "context_head.weight"):
        assert np.max(np.abs(gradients[name])) > 1e-8, ("Unexercised gradient", name)
    np.testing.assert_allclose(normalized, model(xt, ct).detach().numpy(), atol=2e-15, rtol=2e-14)
    np.testing.assert_allclose(raw, model.raw_output(xt, ct).detach().numpy(), atol=2e-12, rtol=2e-14)
    finite_errors = {}
    eps = 1e-6
    for name in ("conv_a.weight", "conv_a.bias", "conv_b.weight", "conv_b.bias", "context_head.weight", "delta.weight"):
        index = np.unravel_index(np.argmax(abs(gradients[name])), gradients[name].shape)
        original = state[name][index]
        state[name][index] = original + eps
        plus = np.dot(vjp(x, context, state, np.zeros(5))[0], derivative)
        state[name][index] = original - eps
        minus = np.dot(vjp(x, context, state, np.zeros(5))[0], derivative)
        state[name][index] = original
        fd = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(fd, gradients[name][index], atol=2e-9, rtol=2e-6)
        finite_errors[name] = float(abs(fd - gradients[name][index]))
    with torch.no_grad():
        by_row = torch.cat([model(xt[i:i + 1], ct[i:i + 1]) for i in range(5)])
        np.testing.assert_allclose(by_row.numpy(), model(xt, ct).numpy(), atol=2e-15, rtol=2e-14)
    y, weight = rng.normal(size=5), rng.uniform(.1, 2, size=5)
    model.zero_grad(set_to_none=True)
    objective = (((model(xt, ct) - torch.from_numpy(y)) ** 2) * torch.from_numpy(weight)).sum() / weight.sum()
    objective.backward()
    loss, _, _, point_gradients = positive_forward_gradient(x, context, y, weight, state)
    np.testing.assert_allclose(loss, float(objective.detach()), atol=2e-15, rtol=2e-14)
    for name, param in model.named_parameters():
        np.testing.assert_allclose(point_gradients[name], param.grad.detach().numpy(), atol=2e-12, rtol=2e-10)
    source_hashes = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                     for path in (__file__, __import__("sequence_context_model_20261018").__file__)}
    return dict(passed=True, new_model_fits=0, optimizer_steps=0, real_data_reads=0,
                synthetic_batch=5, context_head_nonzero_during_gradient_check=True,
                all_parameter_gradients_checked=True, max_numpy_autograd_gradient_error=max_error,
                finite_difference_errors=finite_errors, causal_prefix_equal=True,
                batch_row_invariance=True, zero_head_matches_original_function_exactly=True,
                source_hashes=source_hashes)


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), ensure_ascii=False, indent=2))
