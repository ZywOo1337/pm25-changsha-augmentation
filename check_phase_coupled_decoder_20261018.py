"""Zero-fit preflight of initialization, label scope, and independent VJP."""
from pathlib import Path
import hashlib
import json
import sklearn  # Compatible local runtime must initialize before Torch.
import numpy as np
import torch
from torch.nn import functional as F
from phase_coupled_model_20261018 import PhaseCoupledMLP
import phase_coupled_math_20261018 as maths

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/phase_coupled_decoder_20261018'
OLD = ROOT/'outputs/sequence_context_20261018'
PREVIOUS = ROOT/'outputs/turn_phase_shared_20261018'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def bank(path):
    with np.load(path, allow_pickle=False) as value:
        return {key: value[key].copy() for key in value.files}


def main():
    assert not (OUT/'pretraining_check.json').exists(), 'Do not overwrite a previous preflight.'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a = bank(OUT/'training_arrays.npz')
    labels = bank(OUT/'training_phase_labels.npz')
    contexts = bank(OUT/'train_context.npz')['pooled']
    assert a['dates'][0] == '2015-03-08' and a['dates'][-1] == '2021-02-21'
    expected = np.full(len(a['y_raw']), 4, dtype=np.int64)
    valid = np.zeros(len(expected), dtype=bool)
    for i in range(1, len(expected)-1):
        incoming = a['y_raw'][i]-a['y_raw'][i-1]
        outgoing = a['y_raw'][i+1]-a['y_raw'][i]
        if incoming > 5 and outgoing > 5:
            expected[i] = 0
        elif incoming > 5 and outgoing < -5:
            expected[i] = 1
        elif incoming < -5 and outgoing < -5:
            expected[i] = 2
        elif incoming < -5 and outgoing > 5:
            expected[i] = 3
        valid[i] = True
    np.testing.assert_array_equal(labels['labels'], expected)
    np.testing.assert_array_equal(labels['valid'], valid)
    assert valid.sum() == 2176 and not valid[0] and not valid[-1]
    np.testing.assert_array_equal(labels['class_counts'], np.bincount(expected[valid], minlength=5))
    np.testing.assert_array_equal(labels['class_weights'], 1/np.sqrt(labels['class_counts']))
    for name in ['training_arrays.npz', 'validation_arrays.npz', 'training_reference.json',
                 'guard_reference_A.csv', 'train_context.npz', 'validation_context.npz']:
        assert sha(OUT/name) == sha(OLD/name), name
    x, context, y = map(torch.from_numpy, (a['X_normalized'], contexts, a['y_normalized']))
    lt, vt, wt = map(torch.from_numpy, (labels['labels'], labels['valid'], labels['class_weights']))
    checks = []
    for seed in [42, 2026, 3407]:
        initial = torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt', weights_only=True)
        old = torch.load(OLD/f'shared/seed_{seed}/predictor_initial.pt', weights_only=True)
        previous = torch.load(PREVIOUS/f'shared/seed_{seed}/predictor_initial.pt', weights_only=True)
        assert set(initial) == set(previous) | {'expert_delta.weight', 'expert_delta.bias'}
        for name in previous:
            np.testing.assert_array_equal(initial[name].numpy(), previous[name].numpy())
        for name in old:
            np.testing.assert_array_equal(initial[name].numpy(), old[name].numpy())
        assert sum(initial[name].numel() for name in maths.PARAMETERS) == 9291
        for name in ['expert_delta.weight', 'expert_delta.bias']:
            assert torch.count_nonzero(initial[name]) == 0
        assert sha(OUT/f'shared/seed_{seed}/training_plan.npz') == sha(OLD/f'shared/seed_{seed}/training_plan.npz')
        for name in ['accepted.npz', 'context.npz']:
            assert sha(OUT/f'generation/seed_{seed}'/name) == sha(OLD/f'generation/seed_{seed}'/name)
        model = PhaseCoupledMLP(float(initial['y_min']), float(initial['y_span']), float(initial['y_mean']))
        model.load_state_dict(initial, strict=True)
        prediction, raw, logits, h = model.outputs(x, context)
        expert = model.expert_normalized(h)
        base_raw = model.raw_from_latent(model.layers[4](h).squeeze(-1))
        np.testing.assert_allclose(raw.detach().numpy(), base_raw.detach().numpy(), atol=1e-10, rtol=1e-13)
        for k in range(5):
            np.testing.assert_array_equal(expert[:, k].detach().numpy(), ((base_raw-model.y_min)/model.y_span).detach().numpy())
        inferred = torch.softmax(logits, dim=1)
        np.testing.assert_array_equal(prediction.detach().numpy(), (inferred*expert).sum(1).detach().numpy())
        cal = read(OUT/f'shared/seed_{seed}/phase_coefficient.json')
        independent = maths.hidden_gradient_budget(a['X_normalized'], contexts, a['y_normalized'],
                    labels['labels'], labels['valid'], labels['class_weights'], initial, rho=.2, budget=.2)
        for name, value in independent.items():
            np.testing.assert_allclose(cal[name], value, atol=2e-14, rtol=2e-12)
        # Check the actual model graph uses identical real-only calibration.
        point = (prediction-y).square().mean()
        ce = F.cross_entropy(logits[vt], lt[vt], weight=wt)
        gp = torch.autograd.grad(point, h, retain_graph=True)[0]
        gc = torch.autograd.grad(ce, h, retain_graph=True)[0]
        np.testing.assert_allclose(cal['lambda_value'], .2*float(gp.norm())/float(gc.norm()), atol=2e-14, rtol=2e-12)
        selected = expert[torch.arange(len(x)), lt]
        real = torch.where(vt, .8*(prediction-y).square()+.2*(selected-y).square(), (prediction-y).square())
        objective = real.mean()+cal['lambda_value']*ce
        model.zero_grad(set_to_none=True)
        objective.backward()
        assert model.layers[0].weight.grad[:, 20:26].abs().max() > 1e-8
        assert model.phase_head.weight.grad.abs().max() > 1e-8
        assert model.expert_delta.weight.grad.abs().max() > 1e-8
        with torch.no_grad():
            alone = model.outputs(x[:1], context[:1])
            mixed = model.outputs(torch.cat([x[:1], x[1:2]*100]), torch.cat([context[:1], context[1:2]*100]))
            for k in range(3):
                np.testing.assert_allclose(alone[k].numpy(), mixed[k][:1].numpy(), atol=1e-10, rtol=1e-12)
        checks.append(dict(seed=seed, lambda_value=cal['lambda_value'],
                           point_initial_max_error=float((raw-base_raw).abs().max().detach()),
                           original_PM_gradient_present=True, expert_gradient_present=True,
                           phase_head_initial_same_as_previous=True))
    arithmetic = maths.self_check()
    assert arithmetic['passed']
    for path, digest in read(OUT/'legacy_protection_hashes.json').items():
        assert sha(path) == digest, path
    result = dict(passed=True, new_fits=0, optimizer_steps=0, training_label_values_end='2021-02-21',
                  future_inference_inputs=False, synthetic_phase_labels=0,
                  initial_point_equivalent_with_floating_tolerance=True,
                  true_phase_expert_used_only_for_supervised_training=True,
                  checks=checks, synthetic_arithmetic=arithmetic)
    (OUT/'pretraining_check.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
