"""Independent NumPy arithmetic for a soft phase-coupled concentration decoder.

Each of five positive expert concentrations adds a learned h32-to-scalar delta
to the original concentration latent. The inference output is their mixture
under the predicted phase softmax. Only valid real training rows additionally
supervise the expert indexed by the retrospective training phase label.

No Torch is used by the forward or gradient oracle. The self-check defines an
independent synthetic Torch model locally, reads no experiment data, and fits
or updates no model.
"""
from __future__ import annotations

import numpy as np
from turn_phase_math_20261018 import _forward_cache as shared_forward_cache
from sequence_context_math_20261018 import causal_conv_vjp


PARAMETERS = (
    'layers.0.weight', 'layers.0.bias', 'layers.2.weight', 'layers.2.bias',
    'layers.4.weight', 'layers.4.bias', 'delta.weight', 'conv_a.weight',
    'conv_a.bias', 'conv_b.weight', 'conv_b.bias', 'context_head.weight',
    'phase_head.weight', 'phase_head.bias', 'expert_delta.weight', 'expert_delta.bias',
)


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def _forward_cache(x, context, state):
    _, _, logits, cache = shared_forward_cache(x, context, state)
    s, h = cache['s'], cache['h2']
    expert_offset = h @ s['expert_delta.weight'].T + s['expert_delta.bias']
    expert_z = cache['z'][:, None] + expert_offset
    expert_q = np.logaddexp(0., expert_z)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probability = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    probability = np.exp(log_probability)
    mixture_q = (probability * expert_q).sum(axis=1)
    raw = float(s['y_span']) * mixture_q
    normalized = (raw - float(s['y_min']))/float(s['y_span'])
    expert_raw = float(s['y_span']) * expert_q
    expert_normalized = (expert_raw - float(s['y_min']))/float(s['y_span'])
    cache.update(expert_z=expert_z, expert_q=expert_q, expert_raw=expert_raw,
                 expert_normalized=expert_normalized, phase_probability=probability,
                 phase_log_probability=log_probability, mixture_q=mixture_q)
    return normalized, raw, logits, cache


def forward(x, context, state):
    """Return mixture normalized concentration, raw concentration, and logits."""
    normalized, raw, logits, _ = _forward_cache(x, context, state)
    return normalized, raw, logits


def forward_details(x, context, state):
    """Expose the same forward plus expert values for zero-fit diagnostics."""
    normalized, raw, logits, cache = _forward_cache(x, context, state)
    return dict(normalized=normalized, raw=raw, logits=logits,
                expert_raw=cache['expert_raw'], expert_normalized=cache['expert_normalized'],
                phase_probability=cache['phase_probability'], h2=cache['h2'])


def _vjp(cache, mix_derivative, expert_derivative, ce_logits_derivative):
    """Combine mixture, true-expert, and CE pathways before shared h32 VJP."""
    s, x, h1, h2 = (cache[key] for key in ('s', 'x', 'h1', 'h2'))
    dmix = np.asarray(mix_derivative, dtype=np.float64)
    dexpert = np.asarray(expert_derivative, dtype=np.float64)
    dce = np.asarray(ce_logits_derivative, dtype=np.float64)
    if dmix.shape != (len(x),) or dexpert.shape != (len(x), 5) or dce.shape != (len(x), 5):
        raise ValueError('VJP derivatives must have shapes [batch], [batch,5], [batch,5].')
    p = cache['phase_probability']
    dq = dmix[:, None] * p + dexpert
    dz = dq * np.exp(-np.logaddexp(0., -cache['expert_z']))
    dbase = dz.sum(axis=1, keepdims=True)
    dlogits = (dmix[:, None] * p * (cache['expert_q']-cache['mixture_q'][:, None]) + dce)
    dh2 = (dbase @ s['layers.4.weight'] + dz @ s['expert_delta.weight']
           + dlogits @ s['phase_head.weight'])
    d2 = dh2 * (cache['second'] > 0)
    d1 = (d2 @ s['layers.2.weight']) * (cache['first'] > 0)
    gradients = {}
    for name, d, h in (('layers.0', d1, x[:, :26]), ('layers.2', d2, h1),
                       ('layers.4', dbase, h2), ('phase_head', dlogits, h2),
                       ('expert_delta', dz, h2)):
        gradients[name+'.weight'] = d.T @ h
        gradients[name+'.bias'] = d.sum(axis=0)
    gradients['delta.weight'] = d1.T @ x[:, 26:]
    if cache['context'] is None:
        for name in ['conv_a.weight', 'conv_a.bias', 'conv_b.weight', 'conv_b.bias', 'context_head.weight']:
            gradients[name] = np.zeros_like(s[name])
    else:
        gradients['context_head.weight'] = d1.T @ cache['hb'][:, :, -1]
        dhb = np.zeros_like(cache['hb'])
        dhb[:, :, -1] = d1 @ s['context_head.weight']
        dha, dwb, dbb = causal_conv_vjp(cache['ha'], s['conv_b.weight'], dhb*(cache['zb'] > 0), 2)
        _, dwa, dba = causal_conv_vjp(cache['context'], s['conv_a.weight'], dha*(cache['za'] > 0), 1)
        gradients.update({'conv_a.weight': dwa, 'conv_a.bias': dba,
                          'conv_b.weight': dwb, 'conv_b.bias': dbb})
    assert set(gradients) == set(PARAMETERS)
    return gradients, dh2


def _targets(rx, ry, ax, ay, labels, valid, class_weights, lam, rho):
    ry, ay = np.asarray(ry, dtype=np.float64), np.asarray(ay, dtype=np.float64)
    labels, valid = np.asarray(labels), np.asarray(valid, dtype=bool)
    weights = np.asarray(class_weights, dtype=np.float64)
    if (ry.shape != (len(rx),) or ay.shape != (len(ax),) or labels.shape != (len(rx),)
            or valid.shape != (len(rx),)):
        raise ValueError('Target/label/mask dimensions must agree with their batches.')
    if weights.shape != (5,) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Pass five positive finite class weights.')
    if not np.isfinite(lam) or lam < 0 or not np.isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError('Require finite lam >= 0 and rho in [0,1].')
    active_labels = labels[valid]
    if (not np.equal(active_labels, np.floor(active_labels)).all()
            or (active_labels < 0).any() or (active_labels >= 5).any()):
        raise ValueError('Valid labels must be integer class IDs 0..4.')
    return ry, ay, active_labels.astype(np.int64), valid, weights


def composite(rx, rc, ry, ax, ac, ay, labels, valid, class_weights, lam, state, rho=.2):
    """Return teacher-plus-mixture point loss, real-only CE, total, and VJP.

    Real valid rows use (1-rho)*mixture_error² + rho*true_expert_error².
    Other real rows use mixture_error². Aux rows use only mixture_error² and
    weight 0.1. The full point denominator is n_real + 0.1*n_aux. Weighted CE
    averages class-weighted terms over valid real rows, independently of point.
    """
    ry, ay, active_labels, valid, weights = _targets(rx, ry, ax, ay, labels, valid, class_weights, lam, rho)
    rp, _, rlogits, rcache = _forward_cache(rx, rc, state)
    ap, _, alogits, acache = _forward_cache(ax, ac, state)
    denominator = len(rx) + .1*len(ax)
    if denominator <= 0:
        raise ValueError('At least one point-loss row is required.')
    rweight = np.ones(len(rx))
    rweight[valid] -= rho
    mix_square = rweight*(rp-ry)**2
    active_rows = np.flatnonzero(valid)
    expert_residual = rcache['expert_normalized'][active_rows, active_labels]-ry[valid]
    expert_square = rho*np.sum(expert_residual**2)
    point = float((mix_square.sum() + expert_square + .1*np.sum((ap-ay)**2))/denominator)
    dexpert = np.zeros_like(rlogits)
    dexpert[active_rows, active_labels] = 2*rho*expert_residual/denominator
    dce = np.zeros_like(rlogits)
    ce = 0.
    if valid.any():
        sample_weight = weights[active_labels]
        ce = float(-np.dot(sample_weight, rcache['phase_log_probability'][active_rows, active_labels])/sample_weight.sum())
        selected = rcache['phase_probability'][valid].copy()
        selected[np.arange(len(selected)), active_labels] -= 1
        dce[valid] = lam*sample_weight[:, None]*selected/sample_weight.sum()
    real_gradients, _ = _vjp(rcache, 2*rweight*(rp-ry)/denominator, dexpert, dce)
    aux_gradients, _ = _vjp(acache, .2*(ap-ay)/denominator, np.zeros_like(alogits), np.zeros_like(alogits))
    gradients = {name: real_gradients[name]+aux_gradients[name] for name in PARAMETERS}
    return point, ce, point+lam*ce, gradients


def hidden_gradient_budget(x, context, y, labels, valid, class_weights, state, rho=.2, budget=.2):
    """Real-only initialization calibration, independently of any Torch graph."""
    y = np.asarray(y, dtype=np.float64)
    empty_x, empty_y = np.empty((0, 46)), np.empty(0)
    y, _, active_labels, valid, weights = _targets(x, y, empty_x, empty_y, labels, valid, class_weights, 0., rho)
    prediction, _, logits, cache = _forward_cache(x, context, state)
    row_weight = np.ones(len(x))
    row_weight[valid] -= rho
    active_rows = np.flatnonzero(valid)
    residual = cache['expert_normalized'][active_rows, active_labels]-y[valid]
    dexpert = np.zeros_like(logits)
    dexpert[active_rows, active_labels] = 2*rho*residual/len(x)
    _, gp = _vjp(cache, 2*row_weight*(prediction-y)/len(x), dexpert, np.zeros_like(logits))
    sample_weight = weights[active_labels]
    dce = np.zeros_like(logits)
    selected = cache['phase_probability'][valid].copy()
    selected[np.arange(len(selected)), active_labels] -= 1
    dce[valid] = sample_weight[:, None]*selected/sample_weight.sum()
    _, gc = _vjp(cache, np.zeros(len(x)), np.zeros_like(logits), dce)
    pnorm, cnorm = float(np.linalg.norm(gp)), float(np.linalg.norm(gc))
    point = float((np.sum(row_weight*(prediction-y)**2) + rho*np.sum(residual**2))/len(x))
    ce = float(-np.dot(sample_weight, cache['phase_log_probability'][active_rows, active_labels])/sample_weight.sum())
    return dict(lambda_value=float(budget*pnorm/cnorm), point_loss=point, phase_CE=ce,
                point_hidden_gradient_norm=pnorm, phase_hidden_gradient_norm=cnorm)


def self_check():
    import hashlib
    from pathlib import Path
    import sklearn  # Initialize the compatible local runtime before Torch.
    import torch
    from torch import nn
    from torch.nn import functional as F

    class SyntheticModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(26, 64, dtype=torch.float64), nn.ReLU(),
                                        nn.Linear(64, 32, dtype=torch.float64), nn.ReLU(),
                                        nn.Linear(32, 1, dtype=torch.float64))
            self.delta = nn.Linear(20, 64, bias=False, dtype=torch.float64)
            self.conv_a = nn.Conv1d(42, 16, 3, dtype=torch.float64)
            self.conv_b = nn.Conv1d(16, 16, 3, dilation=2, dtype=torch.float64)
            self.context_head = nn.Linear(16, 64, bias=False, dtype=torch.float64)
            self.phase_head = nn.Linear(32, 5, dtype=torch.float64)
            self.expert_delta = nn.Linear(32, 5, dtype=torch.float64)
            self.register_buffer('y_min', torch.tensor(2., dtype=torch.float64))
            self.register_buffer('y_span', torch.tensor(198., dtype=torch.float64))
            self.register_buffer('offset', torch.tensor(-1.1, dtype=torch.float64))

        def forward(self, x, context):
            first = self.layers[0](x[:, :26])+self.delta(x[:, 26:])
            if context is not None:
                a = torch.relu(self.conv_a(F.pad(context, (2, 0))))
                b = torch.relu(self.conv_b(F.pad(a, (4, 0))))
                first = first+self.context_head(b[:, :, -1])
            h = self.layers[3](self.layers[2](torch.relu(first)))
            logits = self.phase_head(h)
            z = self.layers[4](h)+self.offset+self.expert_delta(h)
            expert = self.y_span*F.softplus(z)
            raw = (F.softmax(logits, dim=1)*expert).sum(dim=1)
            return ((raw-self.y_min)/self.y_span, raw, logits,
                    (expert-self.y_min)/self.y_span, h)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(181020)
    rng = np.random.default_rng(181020)
    model = SyntheticModel()
    rx, ax = rng.normal(size=(7, 46)), rng.normal(size=(3, 46))
    rc, ac = rng.normal(size=(7, 42, 7)), rng.normal(size=(3, 42, 7))
    ry, ay = rng.uniform(0., 1., 7), rng.uniform(0., 1., 3)
    labels = np.array([0, 1, 2, 3, 4, 1, -1], dtype=np.int64)
    valid = np.array([True, True, True, True, True, True, False])
    weights = 1/np.sqrt(np.array([80., 30., 12., 9., 6.]))
    lam, rho = .037, .2
    rxt, axt, rct, act = map(torch.from_numpy, (rx, ax, rc, ac))
    ryt, ayt, vt, lt, wt = map(torch.from_numpy, (ry, ay, valid, labels, weights))
    objective_errors, forward_errors = {}, {}
    max_gradient_error, max_hidden_error = 0., 0.
    final_state, final_gradients = None, None
    for mode in ['zero_experts_zero_context', 'nonzero_experts_nonzero_context', 'without_context']:
        with torch.no_grad():
            if mode == 'zero_experts_zero_context':
                model.context_head.weight.zero_()
                model.expert_delta.weight.zero_()
                model.expert_delta.bias.zero_()
            else:
                model.context_head.weight.copy_(torch.from_numpy(rng.normal(0., .1, (64, 16))))
                model.expert_delta.weight.copy_(torch.from_numpy(rng.normal(0., .1, (5, 32))))
                model.expert_delta.bias.copy_(torch.from_numpy(rng.normal(0., .1, 5)))
        rctx, actx = (None, None) if mode == 'without_context' else (rc, ac)
        rctxt, actxt = (None, None) if mode == 'without_context' else (rct, act)
        model.zero_grad(set_to_none=True)
        rp, raw, logits, expert, h = model(rxt, rctxt)
        ap = model(axt, actxt)[0]
        row_weight = torch.ones(7, dtype=torch.float64)
        row_weight[vt] -= rho
        residual = expert[vt, lt[vt]]-ryt[vt]
        point = ((row_weight*(rp-ryt)**2).sum()+rho*(residual**2).sum()+.1*((ap-ayt)**2).sum())/7.3
        ce = F.cross_entropy(logits[vt], lt[vt], weight=wt)
        total = point+lam*ce
        total.backward()
        state = {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}
        np_point, np_ce, np_total, gradients = composite(rx, rctx, ry, ax, actx, ay, labels, valid, weights, lam, state, rho)
        expected = [float(point.detach()), float(ce.detach()), float(total.detach())]
        np.testing.assert_allclose([np_point, np_ce, np_total], expected, atol=2e-15, rtol=2e-14)
        objective_errors[mode] = float(np.max(abs(np.array([np_point, np_ce, np_total])-expected)))
        actual = forward(rx, rctx, state)
        forward_errors[mode] = max(float(np.max(abs(a-b.detach().numpy()))) for a, b in zip(actual, [rp, raw, logits]))
        for a, b in zip(actual, [rp, raw, logits]):
            np.testing.assert_allclose(a, b.detach().numpy(), atol=2e-12, rtol=2e-13)
        assert set(gradients) == {name for name, _ in model.named_parameters()}
        for name, parameter in model.named_parameters():
            expected_gradient = (np.zeros_like(gradients[name]) if parameter.grad is None else parameter.grad.detach().numpy())
            np.testing.assert_allclose(gradients[name], expected_gradient, atol=2e-12, rtol=2e-10)
            max_gradient_error = max(max_gradient_error, float(np.max(abs(gradients[name]-expected_gradient))))
        # Hidden calibration is a real-only loss, so re-evaluate independently.
        rp2, _, logits2, ex2, h2 = model(rxt, rctxt)
        realpoint = ((row_weight*(rp2-ryt)**2).sum()+rho*((ex2[vt, lt[vt]]-ryt[vt])**2).sum())/7
        realce = F.cross_entropy(logits2[vt], lt[vt], weight=wt)
        gp = torch.autograd.grad(realpoint, h2, retain_graph=True)[0]
        gc = torch.autograd.grad(realce, h2)[0]
        budget = hidden_gradient_budget(rx, rctx, ry, labels, valid, weights, state, rho)
        for key, expected_value in [('point_hidden_gradient_norm', float(gp.norm())),
                                    ('phase_hidden_gradient_norm', float(gc.norm())),
                                    ('lambda_value', .2*float(gp.norm())/float(gc.norm()))]:
            np.testing.assert_allclose(budget[key], expected_value, atol=2e-15, rtol=2e-13)
            max_hidden_error = max(max_hidden_error, abs(budget[key]-expected_value))
        if mode == 'zero_experts_zero_context':
            original, original_raw, _, _ = shared_forward_cache(rx, rctx, state)
            np.testing.assert_allclose(actual[0], original, atol=2e-15, rtol=2e-14)
            np.testing.assert_allclose(actual[1], original_raw, atol=2e-12, rtol=2e-14)
        if mode == 'nonzero_experts_nonzero_context':
            final_state, final_gradients = state, gradients
            assert all(np.max(abs(value)) > 1e-10 for value in gradients.values())
    finite_errors = {}
    eps = 1e-6
    for name in ['expert_delta.weight', 'expert_delta.bias', 'phase_head.weight', 'phase_head.bias',
                 'layers.4.weight', 'layers.2.weight', 'context_head.weight', 'conv_a.weight', 'delta.weight']:
        index = np.unravel_index(np.argmax(abs(final_gradients[name])), final_gradients[name].shape)
        original = final_state[name][index]
        final_state[name][index] = original+eps
        plus = composite(rx, rc, ry, ax, ac, ay, labels, valid, weights, lam, final_state, rho)[2]
        final_state[name][index] = original-eps
        minus = composite(rx, rc, ry, ax, ac, ay, labels, valid, weights, lam, final_state, rho)[2]
        final_state[name][index] = original
        fd = (plus-minus)/(2*eps)
        np.testing.assert_allclose(fd, final_gradients[name][index], atol=2e-9, rtol=2e-6)
        finite_errors[name] = float(abs(fd-final_gradients[name][index]))
    # No valid labels means both teacher-expert loss and CE are absent.
    empty = composite(rx, rc, ry, ax, ac, ay, np.full(7, -1), np.zeros(7, bool), weights, lam, final_state, rho)
    empty_without_teacher = composite(rx, rc, ry, ax, ac, ay, np.full(7, -1), np.zeros(7, bool), weights, 0., final_state, 0.)
    assert empty[1] == 0. and empty[2] == empty[0]
    for a, b in zip(empty[:3], empty_without_teacher[:3]):
        assert a == b
    for name in PARAMETERS:
        np.testing.assert_array_equal(empty[3][name], empty_without_teacher[3][name])
    # Mixture point loss by itself must train the phase head once experts differ.
    assert np.max(abs(empty[3]['phase_head.weight'])) > 1e-9
    assert np.max(abs(empty[3]['expert_delta.weight'])) > 1e-9
    # Neither invalid label values nor the CE class weights enter inference.
    changed_labels = labels.copy()
    changed_labels[-1] = 999
    changed = composite(rx, rc, ry, ax, ac, ay, changed_labels, valid, weights, lam, final_state, rho)
    original = composite(rx, rc, ry, ax, ac, ay, labels, valid, weights, lam, final_state, rho)
    assert changed[:3] == original[:3]
    for name in PARAMETERS:
        np.testing.assert_array_equal(changed[3][name], original[3][name])
    hashes = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
              for path in [__file__, __import__('turn_phase_math_20261018').__file__,
                           __import__('sequence_context_math_20261018').__file__]}
    return dict(passed=True, model_fits=0, optimizer_steps=0, real_data_reads=0,
                synthetic_real_batch=7, synthetic_aux_batch=3, valid_real_phase_rows=6,
                all_parameter_gradients_checked=True, zero_experts_match_original_function=True,
                nonzero_experts_and_context_exercise_all_gradients=True, absent_context_checked=True,
                max_numpy_autograd_gradient_error=max_gradient_error,
                objective_max_abs_errors=objective_errors, forward_max_abs_errors=forward_errors,
                hidden_gradient_budget_max_abs_error=max_hidden_error, finite_difference_errors=finite_errors,
                invalid_labels_ignored=True, no_valid_rows_means_no_CE_or_teacher_loss=True,
                mixture_loss_trains_predicted_phase_when_experts_differ=True,
                synthetic_rows_phase_supervised=False, source_hashes=hashes)


if __name__ == '__main__':
    import json
    print(json.dumps(self_check(), ensure_ascii=False, indent=2))
