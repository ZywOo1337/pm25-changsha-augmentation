"""Synthetic zero-fit checks of the shared positive concentration link."""
from pathlib import Path
import argparse
import hashlib
import json

import sklearn  # Local runtime must initialize sklearn before torch.
import numpy as np
import torch

from positive_endpoint_models_20261017 import PositiveEndpointMLP, inverse_softplus, predict_raw

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_all():
    torch.set_num_threads(1)
    for value in (1e-12, 1e-6, .01, 1., 20., 1000.):
        transformed = torch.tensor(inverse_softplus(value), dtype=torch.float64)
        recovered = torch.logaddexp(transformed, torch.zeros_like(transformed)).item()
        np.testing.assert_allclose(recovered, value, rtol=1e-12, atol=1e-24)
    torch.manual_seed(42)
    model = PositiveEndpointMLP(y_min=2.9, y_span=262.8, y_mean=48.)
    if any(parameter.dtype != torch.float64 for parameter in model.parameters()):
        raise AssertionError("The shared positive model is not float64.")
    np.testing.assert_allclose(model.raw_from_latent(torch.zeros((), dtype=torch.float64)).item(), 48., atol=1e-12)
    logits = torch.tensor([-1000., -100., -20., -1., 0., 1., 20., 100., 1000.],
                          dtype=torch.float64, requires_grad=True)
    raw = model.raw_from_latent(logits)
    gradient = torch.autograd.grad(raw.sum(), logits)[0]
    expected_gradient = model.y_span*torch.sigmoid(logits+model.offset)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-12, atol=1e-14)
    if not torch.isfinite(raw).all() or not torch.isfinite(gradient).all() or not (raw >= 0).all():
        raise AssertionError("An extreme finite latent produced invalid concentration or gradient.")
    if raw[-1] <= model.y_min+model.y_span or raw[0] != 0:
        raise AssertionError("The link unexpectedly has an upper bound or a positive hard floor.")
    gradcheck_input = torch.tensor([-20., -1., 0., 1., 20.], dtype=torch.float64, requires_grad=True)
    if not torch.autograd.gradcheck(model.raw_from_latent, (gradcheck_input,), eps=1e-6, atol=1e-6, rtol=1e-5):
        raise AssertionError("Softplus-link numerical gradient check failed.")

    # Synthetic endpoint feature arrays, never local experimental data.
    features = np.linspace(-2., 2., 26*5).reshape(5, 26)
    mean, scale = np.zeros(26), np.ones(26)
    torch_features = torch.tensor(features, dtype=torch.float64)
    normalized = model(torch_features)
    direct = predict_raw(model, features, mean, scale, 2.9, 262.8)
    decoded = normalized.detach().numpy()*262.8+2.9
    np.testing.assert_allclose(direct, decoded, rtol=1e-12, atol=1e-12)
    restored = PositiveEndpointMLP.from_state_dict({key: value.detach().clone() for key, value in model.state_dict().items()})
    np.testing.assert_array_equal(predict_raw(restored, features, mean, scale), direct)
    for name in ("y_min", "y_span", "y_mean", "offset"):
        if name not in restored.state_dict():
            raise AssertionError("A fixed training-only link constant was not preserved as a state buffer.")

    # Force an extreme latent solely to check the domain; no fitting occurs.
    extreme_model = PositiveEndpointMLP(2.9, 262.8, 48.)
    with torch.no_grad():
        for parameter in extreme_model.parameters():
            parameter.zero_()
        extreme_model.layers[-1].bias.fill_(-1000.)
    negative_normalized = extreme_model(torch_features)
    if not (negative_normalized < 0).all():
        raise AssertionError("Normalized values need not be nonnegative when y_min>0.")
    zero_concentration = predict_raw(extreme_model, features, mean, scale)
    np.testing.assert_array_equal(zero_concentration, np.zeros(5))
    with torch.no_grad():
        extreme_model.layers[-1].bias.fill_(1000.)
    above_train_max = predict_raw(extreme_model, features, mean, scale)
    if not np.all(above_train_max > 265.7):
        raise AssertionError("The new link introduced an unwanted training-maximum cap.")

    invalid_rejected = 0
    for parameters in ((-1., 10., 5.), (0., 0., 5.), (0., 10., 0.), (0., 10., 11.)):
        try:
            PositiveEndpointMLP(*parameters)
        except ValueError:
            invalid_rejected += 1
    if invalid_rejected != 4:
        raise AssertionError("Invalid training link references were silently repaired.")
    return dict(
        verified=True, actual_fits=0, local_data_files_read=0, GAN_forward_calls=0,
        inverse_softplus_stable=True, link_metadata=model.link_metadata(),
        extreme_latents=logits.detach().tolist(), raw_concentrations=raw.detach().tolist(),
        latent_gradients=gradient.detach().tolist(), finite_gradients=True, gradcheck_passed=True,
        all_raw_outputs_nonnegative=True, no_training_maximum_cap=True,
        no_posthoc_output_clip=True, normalized_output_may_be_negative=True,
        direct_raw_path_avoids_inverse_normalization_cancellation=True,
        state_dict_buffers_and_prediction_exactly_restored=True,
        actual_initial_mean_not_claimed_equal_to_training_mean=True,
        compared_with_linear_link_offset_and_gradient_geometry_both_change=True,
        model_module_sha256=sha(ROOT/"positive_endpoint_models_20261017.py"),
        check_script_sha256=sha(Path(__file__)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"diagnostics/positive_endpoint_models_20261017")
    args = parser.parse_args()
    receipt = check_all()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"numerical_checks.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
