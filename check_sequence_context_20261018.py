"""Prepared-input preflight for the matched-capacity causal context study.

This checker performs no optimizer step, fit, or raw-source numeric read. It
uses only the explicitly capped prepared witness (through 2022-02-28), and
independently reconstructs contexts and the first composite gradient of every
seed/arm before the training runner is permitted to start.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np
import sklearn  # Initialize the compatible local OpenMP runtime before Torch.
import torch

from physics_delta_predictor_20261018 import EnvironmentDeltaMLP
from sequence_context_model_20261018 import SequenceContextMLP
import sequence_context_math_20261018 as maths

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/sequence_context_20261018"
OLD = ROOT / "outputs/peak_environment_delta_20261018"
SEEDS = [42, 2026, 3407]
ARMS = {"P_pool": ("pooled", 0.), "O_order": ("ordered", 0.),
        "B_boundary": ("ordered", .002)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bank(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def close(actual, expected, atol=1e-12, rtol=1e-12):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def context_modes(normalized21):
    """Independent arithmetic; no runner assembly helper is called."""
    mean = np.broadcast_to(normalized21.mean(axis=2)[:, :, None], normalized21.shape)
    std = np.broadcast_to(np.sqrt(((normalized21 - mean) ** 2).mean(axis=2))[:, :, None], normalized21.shape)
    return {"ordered": np.concatenate((normalized21, std), axis=1),
            "pooled": np.concatenate((mean, std), axis=1)}


def verify_contexts(a, v, r):
    w = bank(OUT / "context_build_witness.npz")
    dates = w["prefix_dates"].astype("datetime64[D]")
    assert len(dates) == 2557
    assert dates[0] == np.datetime64("2015-03-01")
    assert dates[-1] == np.datetime64("2022-02-28")
    np.testing.assert_array_equal(np.diff(dates), np.full(2556, np.timedelta64(1, "D")))
    assert w["prefix_env"].shape == (2557, 20)
    assert w["prefix_pm"].shape == (2557,)
    for name in ("prefix_env", "prefix_pm", "env_mean", "env_scale"):
        assert np.isfinite(w[name]).all(), name
    assert np.all(w["prefix_pm"] >= 0)
    np.testing.assert_array_equal(w["env_mean"], a["X_mean"][:20])
    np.testing.assert_array_equal(w["env_scale"], a["X_scale"][:20])
    assert np.all(w["env_scale"] > 0)
    assert float(w["y_min"]) == r["y_min"] and float(w["y_span"]) == r["y_span"]
    # The underlying reference stays exactly the old own-training reference.
    oldref = read(OLD / "training_reference.json")
    assert r == oldref["reference"]
    for name in ("training_arrays.npz", "validation_arrays.npz", "training_reference.json", "guard_reference_A.csv"):
        assert sha(OUT / name) == sha(OLD / name), name
    # Re-summing a differently strided view can alter final floating bits;
    # scaler preservation itself is asserted exactly against the old arrays.
    close(w["env_mean"], a["X_raw"][:, :20].mean(axis=0), atol=1e-10)
    # Existing scalers, not a context-window or validation-derived scaler.
    close(w["env_scale"], np.where(a["X_raw"][:, :20].std(axis=0) > 0,
                                 a["X_raw"][:, :20].std(axis=0), 1.), atol=1e-10)
    result = {}
    for kind, arrays, endpoint_ids in (("train", a, a["endpoint_ids"]),
                                       ("validation", v, w["validation_ids"])):
        env_ids = w[("training" if kind == "train" else kind) + "_env_ids"]
        pm_ids = w[("training" if kind == "train" else kind) + "_pm_ids"]
        expected_env = endpoint_ids[:, None] + np.arange(-6, 1)[None, :]
        expected_pm = endpoint_ids[:, None] + np.arange(-7, 0)[None, :]
        np.testing.assert_array_equal(env_ids, expected_env)
        np.testing.assert_array_equal(pm_ids, expected_pm)
        assert env_ids.min() >= 0 and pm_ids.min() >= 0
        assert np.all(env_ids <= endpoint_ids[:, None])
        assert np.all(pm_ids < endpoint_ids[:, None])
        np.testing.assert_array_equal(dates[endpoint_ids].astype(str), arrays["dates"])
        np.testing.assert_array_equal(w["prefix_env"][endpoint_ids], arrays["X_raw"][:, :20])
        np.testing.assert_array_equal(w["prefix_pm"][endpoint_ids], arrays["y_raw"])
        env = ((w["prefix_env"][env_ids] - w["env_mean"]) / w["env_scale"]).transpose(0, 2, 1)
        pm = (w["prefix_pm"][pm_ids] - r["y_min"]) / r["y_span"]
        normalized = np.concatenate((env, pm[:, None, :]), axis=1)
        prepared = bank(OUT / f"{kind}_context.npz")
        np.testing.assert_array_equal(prepared["normalized21"], normalized)
        expected_modes = context_modes(normalized)
        for mode in ("ordered", "pooled"):
            close(prepared[mode], expected_modes[mode])
            assert prepared[mode].shape == (len(endpoint_ids), 42, 7)
            assert np.isfinite(prepared[mode]).all()
        # Pooled input must contain no position-dependent temporal information.
        np.testing.assert_array_equal(prepared["pooled"], np.repeat(prepared["pooled"][:, :, :1], 7, axis=2))
        close(prepared["ordered"][:, 21:], prepared["pooled"][:, 21:])
        if kind == "train":
            assert str(dates[endpoint_ids].max()) == "2021-02-21"
            assert str(dates[pm_ids].max()) == "2021-02-20"
            assert len(endpoint_ids) == 2178
        else:
            assert str(dates[endpoint_ids].min()) == "2021-03-01"
            assert str(dates[endpoint_ids].max()) == "2022-02-28"
            assert len(endpoint_ids) == 365
        result[kind] = prepared
    gap = (np.datetime64(str(v["dates"][0])) - np.datetime64(str(a["dates"][-1]))).astype(int) - 1
    assert gap == 7
    boundary = bank(OUT / "real_boundary_pairs.npz")
    high = a["y_raw"] > 75
    right = np.flatnonzero(high[1:] != high[:-1]) + 1
    expected = np.stack((right - 1, right), axis=1)
    np.testing.assert_array_equal(boundary["indices"], expected)
    np.testing.assert_array_equal(boundary["high_labels"], high[expected].astype(float))
    np.testing.assert_array_equal(boundary["dates"], a["dates"][expected])
    np.testing.assert_array_equal(np.diff(a["dates"][expected].astype("datetime64[D]"), axis=1),
                                  np.full((len(expected), 1), np.timedelta64(1, "D")))
    assert np.all(boundary["high_labels"][:, 0] != boundary["high_labels"][:, 1])
    assert boundary["dates"].astype("datetime64[D]").max() <= np.datetime64("2021-02-21")
    return result["train"], result["validation"], boundary


def main():
    assert OUT.exists(), "Run --prepare before the checker."
    assert not (OUT / "training_started.json").exists(), "Preflight must precede all fits."
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    import run_sequence_context_20261018 as runner
    protocol = read(OUT / "protocol_before_training.json")["protocol"]
    assert protocol == runner.protocol()
    assert protocol["new_predictor_fits"] == 9 and protocol["new_GAN_fits"] == 0
    assert protocol["numeric_cap"] == "2022-02-28" and protocol["no_outer_evaluation"]
    source_hashes = read(OUT / "prepared_source_hashes.json")
    for path, digest in source_hashes.items():
        assert sha(path) == digest, path
    synthetic = maths.self_check()
    assert synthetic["passed"]
    a, v = bank(OUT / "training_arrays.npz"), bank(OUT / "validation_arrays.npz")
    ref = read(OUT / "training_reference.json")
    r = ref["reference"]
    tc, vc, bd = verify_contexts(a, v, r)
    checks = []
    max_gradient_error = max_objective_error = max_initial_raw_difference = 0.
    for seed in SEEDS:
        shared = OUT / f"shared/seed_{seed}"
        initial = torch.load(shared / "predictor_initial.pt", weights_only=True)
        oldstate = torch.load(OLD / f"shared/seed_{seed}/predictor_initial.pt", weights_only=True)
        for key, value in oldstate.items():
            assert torch.equal(initial[key], value), key
        assert torch.count_nonzero(initial["context_head.weight"]) == 0
        plan = bank(shared / "training_plan.npz")
        assert sha(shared / "training_plan.npz") == sha(OLD / f"shared/seed_{seed}/training_plan.npz")
        assert plan["real_orders"].shape == (200, len(a["y_raw"]))
        np.testing.assert_array_equal(np.sort(plan["real_orders"], axis=1),
                                      np.broadcast_to(np.arange(len(a["y_raw"])), plan["real_orders"].shape))
        orders = bank(shared / "boundary_orders.npz")["orders"]
        generator = np.random.default_rng(seed + 181021)
        expected = np.stack([generator.permutation(len(bd["indices"])) for _ in range(200)])
        np.testing.assert_array_equal(orders, expected)
        auxfolder = OUT / f"generation/seed_{seed}"
        assert sha(auxfolder / "accepted.npz") == sha(OLD / f"generation/seed_{seed}/accepted.npz")
        aux, ac = bank(auxfolder / "accepted.npz"), bank(auxfolder / "context.npz")
        assert len(aux["y_raw"]) == 109
        np.testing.assert_array_equal(np.sort(plan["aux_orders"], axis=1),
                                      np.broadcast_to(np.arange(109), plan["aux_orders"].shape))
        reconstructed = tc["normalized21"][aux["source_positions"]].copy()
        reconstructed[:, :20, -1] = (aux["X_raw"][:, :20] - a["X_mean"][:20]) / a["X_scale"][:20]
        np.testing.assert_array_equal(ac["normalized21"], reconstructed)
        for mode, expected_context in context_modes(reconstructed).items():
            close(ac[mode], expected_context)
        # Generated endpoint may change current environment only; no past PM is generated.
        np.testing.assert_array_equal(ac["normalized21"][:, :, :-1], tc["normalized21"][aux["source_positions"]][:, :, :-1])
        np.testing.assert_array_equal(ac["normalized21"][:, 20, :], tc["normalized21"][aux["source_positions"]][:, 20, :])
        initial_model = SequenceContextMLP(r["y_min"], r["y_span"], r["y_mean"])
        initial_model.load_state_dict(initial)
        old = EnvironmentDeltaMLP(r["y_min"], r["y_span"], r["y_mean"])
        old.load_state_dict(oldstate)
        # Check all prepared real train/validation/aux endpoints, not only the first batch.
        for features, contexts in [(a["X_normalized"], tc),
                                    ((v["X_raw"] - a["X_mean"]) / a["X_scale"], vc),
                                    ((aux["X_raw"] - a["X_mean"]) / a["X_scale"], ac)]:
            tx = torch.tensor(features, dtype=torch.float64)
            with torch.no_grad():
                previous = old.raw_output(tx)
                for mode in ("pooled", "ordered"):
                    current = initial_model.raw_output(tx, torch.tensor(contexts[mode], dtype=torch.float64))
                    assert torch.equal(current, previous), (seed, mode, "initial function changed")
                    max_initial_raw_difference = max(max_initial_raw_difference, float(torch.max(abs(current - previous))))
        ids = plan["real_orders"][0, :256]
        auxids = np.array_split(plan["aux_orders"][0], 9)[0]
        bids = np.array_split(orders[0], 9)[0]
        bi = bd["indices"][bids].reshape(-1)
        ax = (aux["X_raw"] - a["X_mean"]) / a["X_scale"]
        ay = (aux["y_raw"] - r["y_min"]) / r["y_span"]
        for arm, (mode, coefficient) in ARMS.items():
            model = SequenceContextMLP(r["y_min"], r["y_span"], r["y_mean"])
            model.load_state_dict(initial)
            rx, rc, ry = a["X_normalized"][ids], tc[mode][ids], a["y_normalized"][ids]
            sx, sc, sy = ax[auxids], ac[mode][auxids], ay[auxids]
            rx_t, rc_t, ry_t, sx_t, sc_t, sy_t = [torch.tensor(array, dtype=torch.float64)
                                                 for array in (rx, rc, ry, sx, sc, sy)]
            point = ((model(rx_t, rc_t) - ry_t).square().sum() +
                     .1 * (model(sx_t, sc_t) - sy_t).square().sum()) / (len(ids) + .1 * len(auxids))
            xb = np.concatenate((rx, sx)); cb = np.concatenate((rc, sc))
            yb = np.concatenate((ry, sy)); wb = np.r_[np.ones(len(ry)), np.full(len(sy), .1)]
            expected_point, _, _, gradients = maths.positive_forward_gradient(xb, cb, yb, wb, initial)
            boundary = point.new_zeros(())
            expected_boundary = 0.
            if coefficient:
                bx, bc, target = a["X_normalized"][bi], tc[mode][bi], bd["high_labels"][bids].reshape(-1)
                raw = model.raw_output(torch.tensor(bx, dtype=torch.float64), torch.tensor(bc, dtype=torch.float64))
                boundary = torch.nn.functional.binary_cross_entropy_with_logits((raw - 75.) / 10., torch.tensor(target, dtype=torch.float64))
                _, raw_np, _ = maths.vjp(bx, bc, initial, np.zeros(len(bi)))
                logits = (raw_np - 75.) / 10.
                expected_boundary = float(np.mean(np.logaddexp(0, logits) - target * logits))
                sigmoid = np.exp(-np.logaddexp(0, -logits))
                derivative = coefficient * (sigmoid - target) * r["y_span"] / (10. * len(bi))
                _, _, bg = maths.vjp(bx, bc, initial, derivative)
                gradients = {name: value + bg[name] for name, value in gradients.items()}
            objective = point + coefficient * boundary
            objective.backward()
            expected_objective = expected_point + coefficient * expected_boundary
            close(float(point.detach()), expected_point)
            close(float(boundary.detach()), expected_boundary)
            close(float(objective.detach()), expected_objective)
            max_objective_error = max(max_objective_error, abs(float(objective.detach()) - expected_objective))
            assert set(gradients) == {name for name, _ in model.named_parameters()}
            for name, param in model.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(), (seed, arm, name)
                actual = param.grad.detach().numpy()
                close(actual, gradients[name], atol=2e-12, rtol=2e-10)
                max_gradient_error = max(max_gradient_error, float(np.max(abs(actual - gradients[name]))))
                if name.startswith(("conv_a.", "conv_b.")):
                    assert np.count_nonzero(actual) == 0, "Zero initial head implies zero first conv gradients."
            assert torch.count_nonzero(model.context_head.weight.grad) > 0
            checks.append(dict(seed=seed, arm=arm, context=mode, real_batch=len(ids), aux_batch=len(auxids),
                               boundary_pairs=len(bids), boundary_positions=len(bi), point_loss=float(point.detach()),
                               boundary_loss=float(boundary.detach()), total_loss=float(objective.detach()),
                               parameter_gradients_finite_and_matched=True, first_conv_zero_gradient_expected=True,
                               initial_function_exact_old46=True))
    for path, digest in source_hashes.items():
        assert sha(path) == digest, path
    assert len(checks) == 9
    receipt = dict(passed=True, time=runner.now(), new_model_fits=0, optimizer_steps=0, raw_source_numeric_reads=0,
                   prepared_numeric_cap="2022-02-28", validation_future_inputs=False,
                   training_end="2021-02-21", gap_days=7, real_training_rows=len(a["y_raw"]),
                   validation_rows=len(v["y_raw"]), all_nine_seed_arm_first_batches_checked=True,
                   independent_context_reconstruction=True, boundary_pairs=len(bd["indices"]),
                   boundary_labels_real_training_only=True, auxiliary_rows_per_seed=109,
                   auxiliary_context_final_environment_only_changed=True, GAN_fits=0,
                   original_arrays_scalers_and_auxiliaries_byte_identical=True,
                   max_initial_raw_difference=max_initial_raw_difference,
                   objective_max_error=max_objective_error, gradient_max_error=max_gradient_error,
                   synthetic_nonzero_head_gradient_causality_check=synthetic,
                   checks=checks, prepared_sources_unchanged=True,
                   checker_sha256=sha(__file__), model_sha256=sha(ROOT / "sequence_context_model_20261018.py"),
                   math_sha256=sha(ROOT / "sequence_context_math_20261018.py"))
    (OUT / "pretraining_check.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in receipt.items() if key not in ("checks", "synthetic_nonzero_head_gradient_causality_check")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
