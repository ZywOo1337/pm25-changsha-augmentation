"""Synthetic-only numerical checks for the fixed EPL adaptation; zero fits."""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json
import math

import sklearn  # Local Windows environment requires sklearn before torch.
import numpy as np
import torch

import epl_loss_20261017 as loss

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(actual, expected, atol=1e-12, rtol=1e-12):
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=atol, rtol=rtol)


def check_all():
    torch.set_num_threads(1)
    # Three branches plus the exact-fit extreme cusp.
    target = torch.tensor([.25, .75, .75, .75], dtype=torch.float64)
    prediction = torch.tensor([.50, .50, 1.00, .75], dtype=torch.float64, requires_grad=True)
    pointwise = loss.epl_pointwise(prediction, target, .6, lam=2.)
    expected_loss = np.asarray([.25**2, math.expm1(.25), math.expm1(.125), 0.])
    expected_gradient = np.asarray([.5, -math.exp(.25), math.exp(.125)/2., .5])
    gradient = torch.autograd.grad(pointwise.sum(), prediction)[0]
    close(pointwise.detach().numpy(), expected_loss)
    close(gradient.detach().numpy(), expected_gradient)
    close(loss.epl_mean(prediction, target, .6).detach().item(), expected_loss.mean())

    # Equality belongs to the extreme branch.  The just-below case is ordinary.
    equality_y = torch.tensor([.6, .6-1e-8], dtype=torch.float64)
    equality_p = (equality_y-.2).clone().detach().requires_grad_(True)
    equality_values = loss.epl_pointwise(equality_p, equality_y, .6)
    close(equality_values.detach().numpy(), [math.expm1(.2), .2**2])

    near_zero = torch.tensor([.75-1e-8, .75, .75+1e-8, .25],
                             dtype=torch.float64, requires_grad=True)
    near_zero_target = torch.tensor([.75, .75, .75, .25], dtype=torch.float64)
    near_zero_values = loss.epl_pointwise(near_zero, near_zero_target, .6)
    near_zero_gradient = torch.autograd.grad(near_zero_values.sum(), near_zero)[0]
    close(near_zero_gradient.detach().numpy(),
          [-math.exp(1e-8), .5, math.exp(1e-8/2.)/2., 0.])

    # Autograd must agree with numerical differentiation away from branch
    # boundaries.  The exact zero cusp is checked analytically, not gradchecked.
    gradcheck_input = torch.tensor([.35, .45, .95], dtype=torch.float64, requires_grad=True)
    gradcheck_target = torch.tensor([.25, .75, .75], dtype=torch.float64)
    gradcheck_ok = bool(torch.autograd.gradcheck(
        lambda p: loss.epl_pointwise(p, gradcheck_target, .6, lam=2.),
        (gradcheck_input,), eps=1e-6, atol=1e-6, rtol=1e-5))
    if not gradcheck_ok:
        raise AssertionError("EPL gradient check failed.")

    # Unselected exponential branches must not overflow even in float32.
    normal_huge = torch.tensor([10_000.], dtype=torch.float32, requires_grad=True)
    normal_zero = torch.zeros_like(normal_huge)
    normal_value = loss.epl_mean(normal_huge, normal_zero, .6)
    normal_gradient = torch.autograd.grad(normal_value, normal_huge)[0]
    close(normal_value.detach().item(), 100_000_000., atol=0, rtol=0)
    close(normal_gradient.detach().item(), 20_000., atol=0, rtol=0)

    # Actual selected exponential overflow fails rather than clipping the
    # exponent or switching to another loss/precision.
    selected_overflow_rejected = []
    for scalar in (-1000., 1000.):
        try:
            loss.epl_mean(torch.tensor([scalar], dtype=torch.float64),
                          torch.tensor([.8], dtype=torch.float64), .6)
        except FloatingPointError:
            selected_overflow_rejected.append(scalar)
    # -1000 underprediction has exp(1000.8); +1000 uses exp(499.6), which is
    # finite in float64 and must remain finite instead of being declared bad.
    if selected_overflow_rejected != [-1000.]:
        raise AssertionError("Selected finite/overflow branch handling is wrong.")
    finite_large = loss.epl_mean(torch.tensor([1000.], dtype=torch.float64),
                                 torch.tensor([.8], dtype=torch.float64), .6)
    if not torch.isfinite(finite_large):
        raise AssertionError("Finite selected exponential was incorrectly rejected.")
    try:
        loss.epl_mean(torch.tensor([2000.], dtype=torch.float64),
                      torch.tensor([.8], dtype=torch.float64), .6)
    except FloatingPointError:
        selected_overflow_rejected.append(2000.)
    if selected_overflow_rejected != [-1000., 2000.]:
        raise AssertionError("Real selected positive overflow was not rejected.")

    # Histogram fixture: zero-anchored four bins.  Mode=1; bin2 is still above
    # average, bin3 crosses below it and includes maximum=40 at its right end.
    calibration = np.repeat(np.asarray([0., 10., 20., 30., 40.]), [1, 12, 6, 1, 1])
    reference = loss.fit_training_reference(calibration)
    if (reference["histogram_edges"] != [0., 10., 20., 30., 40.] or
            reference["histogram_counts"] != [1, 12, 6, 2] or
            reference["mode_bin"] != 1 or reference["selected_bin"] != 3 or
            reference["gamma_raw"] != 30. or reference["n"] != 21):
        raise AssertionError("Fixed bin edges, right endpoint or descending crossing disagrees.")
    close(reference["gamma_normalized"], .75)
    json.dumps(reference, allow_nan=False)
    equal_mass_reference = loss.fit_training_reference(
        np.repeat(np.asarray([0., 10., 20., 40.]), [1, 10, 5, 4]))
    if equal_mass_reference["gamma_raw"] != 30.:
        raise AssertionError("Preceding-bin equality must be accepted by the frozen >= rule.")
    tied_mode_reference = loss.fit_training_reference(
        np.repeat(np.asarray([0., 10., 20., 40.]), [8, 8, 2, 2]))
    if tied_mode_reference["mode_bin"] != 0 or tied_mode_reference["gamma_raw"] != 20.:
        raise AssertionError("Tied modes must retain the first maximum-count bin.")

    # Physical unit conversion must transform the declared bin width as well
    # as the values.  Do not apply a numerical width of 10 to different units.
    factor = 1000.
    converted_reference = loss.fit_training_reference(calibration*factor, bin_width=10.*factor)
    close(converted_reference["gamma_raw"], reference["gamma_raw"]*factor)
    close(converted_reference["gamma_normalized"], reference["gamma_normalized"])
    raw_y = torch.tensor([10., 35., 40.], dtype=torch.float64)
    raw_p = torch.tensor([12., 25., 45.], dtype=torch.float64)
    before = loss.epl_pointwise((raw_p-reference["y_min"])/reference["y_span"],
                                (raw_y-reference["y_min"])/reference["y_span"],
                                reference["gamma_normalized"])
    after = loss.epl_pointwise((raw_p*factor-converted_reference["y_min"])/converted_reference["y_span"],
                               (raw_y*factor-converted_reference["y_min"])/converted_reference["y_span"],
                               converted_reference["gamma_normalized"])
    close(before.numpy(), after.numpy())

    # No crossing and zero target span are explicit not-applicable outcomes.
    inapplicable = []
    for name, values in (("constant", np.repeat(10., 5)),
                         ("no_crossing", np.asarray([0., 10., 20., 30., 40.]))):
        try:
            loss.fit_training_reference(values)
        except loss.EPLNotApplicableError:
            inapplicable.append(name)
    if inapplicable != ["constant", "no_crossing"]:
        raise AssertionError("An inapplicable fixture silently received a fallback threshold.")

    nonfinite_rejected = False
    try:
        loss.epl_mean(torch.tensor([float("nan")], dtype=torch.float64),
                      torch.tensor([.8], dtype=torch.float64), .6)
    except FloatingPointError:
        nonfinite_rejected = True
    if not nonfinite_rejected:
        raise AssertionError("Nonfinite predictions were not rejected.")

    broadcast_rejected = False
    try:
        loss.epl_mean(torch.zeros((2, 1), dtype=torch.float64),
                      torch.zeros(2, dtype=torch.float64), .6)
    except ValueError:
        broadcast_rejected = True
    if not broadcast_rejected:
        raise AssertionError("A shape mismatch silently broadcast the loss batch.")

    return dict(
        verified=True, new_fits=0, local_data_files_read=0, GAN_forward_calls=0,
        synthetic_cases_only=True, original_three_branches_verified=True,
        pointwise_values=pointwise.detach().tolist(), prediction_gradients=gradient.detach().tolist(),
        lambda_fixed=2., extreme_equal_threshold_is_extreme=True,
        extreme_zero_right_gradient=.5, extreme_zero_left_derivative=-1.,
        zero_cusp_smoothed=False, gradcheck_away_from_boundaries=gradcheck_ok,
        near_zero_prediction_gradients=near_zero_gradient.detach().tolist(),
        normal_exact_fit_gradient=0.,
        unselected_exponential_overflow_avoided=True,
        selected_overflow_rejected=selected_overflow_rejected,
        no_hard_exponent_clip=True, finite_large_selected_exponential_preserved=True,
        nonfinite_input_rejected=nonfinite_rejected, histogram_fixture=reference,
        previous_bin_mass_equality_accepted=True, first_tied_mode_selected=True,
        mismatched_shapes_rejected=broadcast_rejected,
        unit_conversion_invariant_with_bin_width_conversion=True,
        target_scale_fixed_to_training=True,
        normal_square_and_extreme_exponential_have_different_small_error_shapes=True,
        normalization_is_part_of_adapted_loss_definition=True,
        inapplicable_without_fallback=inapplicable,
        loss_module_sha256=sha(ROOT/"epl_loss_20261017.py"),
        check_script_sha256=sha(Path(__file__)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT/"diagnostics"/"epl_loss_20261017")
    args = parser.parse_args()
    result = check_all()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"numerical_checks.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
