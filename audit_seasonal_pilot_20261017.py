"""Independent, zero-fit audit for the fixed six-arm seasonal GAN pilot.

The training runner is deliberately not imported.  NumPy reconstructs the
positive MLP forward pass, weighted objective, backpropagation and first Adam
update.  Readers are bounded to saved fit/validation artifacts; this program
does not open the full raw source table or execute an optimizer step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error  # initialize sklearn before torch
import torch
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"outputs/seasonal_hybrid_pilot_20261017"
OLD = ROOT/"outputs/positive_temporal_20261017/fold_main/inner"
REVIEW = ROOT/"diagnostics/seasonal_pilot_review_20261017"
SEEDS = (42, 2026, 3407)
ARMS = tuple("ABCDEF")
SOURCES: dict[str, str] = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest, path
    SOURCES[str(path)] = digest
    return path


def js(path):
    return json.loads(track(path).read_text(encoding="utf-8"))


def npz(path):
    with np.load(track(path), allow_pickle=False) as bank:
        return {name: bank[name].copy() for name in bank.files}


def csv(path):
    return pd.read_csv(track(path), float_precision="round_trip")


def checkpoint(path):
    return torch.load(track(path), map_location="cpu", weights_only=True)


def close(actual, expected, atol=1e-10, rtol=1e-11):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=True)
    difference = np.abs(actual.astype(float)-expected.astype(float))
    return float(np.max(difference[np.isfinite(difference)], initial=0.))


def tensor_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def positive_forward_gradient(x, y, weights, state):
    """Independent weighted normalized MSE for the common positive MLP."""
    state = {name: tensor_numpy(value) for name, value in state.items()}
    x, y, weights = np.asarray(x), np.asarray(y), np.asarray(weights)
    assert x.shape == (len(y), 26) and weights.shape == y.shape
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.isfinite(weights).all() and (weights > 0).all()
    names = ["layers.0", "layers.2", "layers.4"]
    w = [state[name+".weight"] for name in names]
    b = [state[name+".bias"] for name in names]
    z1 = x @ w[0].T + b[0]
    h1 = np.maximum(z1, 0)
    z2 = h1 @ w[1].T + b[1]
    h2 = np.maximum(z2, 0)
    latent = (h2 @ w[2].T + b[2])[:, 0]
    shifted = latent + float(state["offset"])
    span, minimum = float(state["y_span"]), float(state["y_min"])
    raw = np.logaddexp(shifted, 0)*span
    normalized = (raw-minimum)/span
    sigmoid = np.empty_like(shifted)
    mask = shifted >= 0
    sigmoid[mask] = 1/(1+np.exp(-shifted[mask]))
    value = np.exp(shifted[~mask])
    sigmoid[~mask] = value/(1+value)
    error = normalized-y
    objective = float(np.dot(weights, error**2)/weights.sum())
    d3 = (2*error*weights*sigmoid/weights.sum())[:, None]
    d2 = (d3 @ w[2])*(z2 > 0)
    d1 = (d2 @ w[1])*(z1 > 0)
    dws = [d1.T @ x, d2.T @ h1, d3.T @ h2]
    dbs = [d1.sum(0), d2.sum(0), d3.sum(0)]
    gradients = {key: value for name, dw, db in zip(names, dws, dbs)
                 for key, value in ((name+".weight", dw), (name+".bias", db))}
    return objective, normalized, raw, gradients


def first_adam(parameters, gradients, lr=.001, betas=(.9, .999), eps=1e-8):
    after, moments = {}, {}
    for name, parameter in parameters.items():
        parameter, gradient = tensor_numpy(parameter), np.asarray(gradients[name])
        mean = (1-betas[0])*gradient
        square = (1-betas[1])*gradient**2
        after[name] = parameter-lr*(mean/(1-betas[0]))/(np.sqrt(square/(1-betas[1]))+eps)
        moments[name] = dict(exp_avg=mean, exp_avg_sq=square)
    return after, moments


def independent_metrics(y, lag1, prediction):
    y, lag1, prediction = map(lambda a: np.asarray(a, dtype=float), (y, lag1, prediction))
    assert y.ndim == 1 and y.shape == lag1.shape == prediction.shape
    assert np.isfinite(y).all() and np.isfinite(lag1).all() and np.isfinite(prediction).all()
    delta = y-lag1
    masks = dict(all=np.ones(len(y), bool), high=y > 75, clean=y <= 75,
                 gt115=y > 115, gt150=y > 150,
                 high_rise=(y > 75)&(delta > 0), high_fall=(y > 75)&(delta < 0),
                 transition_down=(lag1 > 75)&(y <= 75))
    result = {}
    for name, mask in masks.items():
        error = prediction[mask]-y[mask]
        result["n_"+name] = int(mask.sum())
        result["rmse_"+name] = float(np.sqrt(np.mean(error**2))) if len(error) else np.nan
        result["mae_"+name] = float(np.mean(np.abs(error))) if len(error) else np.nan
        result["bias_"+name] = float(np.mean(error)) if len(error) else np.nan
    return result


def gan_numpy_generator(context, noise, labels, seasons, state, season_on, dropout,
                        dropout_seed=None):
    """Explicit LSTM gates and dense layers, with a fixed dropout mask only."""
    s = {name: tensor_numpy(value) for name, value in state.items()}
    context, noise = np.asarray(context, np.float32), np.asarray(noise, np.float32)
    labels, seasons = np.asarray(labels, int), np.asarray(seasons, np.float32)
    width = s["lstm.weight_hh_l0"].shape[1]
    h = np.zeros((len(context), width), np.float32)
    c = np.zeros_like(h)
    for t in range(context.shape[1]):
        gates = (context[:, t] @ s["lstm.weight_ih_l0"].T+s["lstm.bias_ih_l0"]
                 + h @ s["lstm.weight_hh_l0"].T+s["lstm.bias_hh_l0"])
        i, f, g, o = np.split(gates, 4, axis=1)
        i, f, o = [1/(1+np.exp(-v)) for v in (i, f, o)]
        c = f*c+i*np.tanh(g)
        h = o*np.tanh(c)
    season = seasons if season_on else np.zeros_like(seasons)
    z = np.concatenate([h, noise, s["embedding.weight"][labels], season], 1)
    hidden = np.maximum(z @ s["output.0.weight"].T+s["output.0.bias"], 0)
    if dropout_seed is not None:
        # Only PyTorch's saved random mask is reused; all numerical network
        # transforms and the objective below are recomputed with NumPy.
        torch.manual_seed(int(dropout_seed))
        mask = torch.nn.functional.dropout(torch.ones(hidden.shape, dtype=torch.float32),
                                           p=float(dropout), training=True).numpy()
        hidden = hidden*mask
    return s["class_means"][labels]+hidden @ s["output.3.weight"].T+s["output.3.bias"]


def gan_numpy_map(primitive, minimum, span, names, beta):
    """Independent shared smooth domain map, preserving PyTorch threshold20."""
    primitive, minimum, span = map(lambda a: np.asarray(a, np.float32), (primitive, minimum, span))
    raw = primitive*span[:18]+minimum[:18]
    nonnegative = {"PM25", "MDA8", "NO2", "BLH", "SSR", "SLP", "TP", "T2m"}
    for i, name in enumerate(names):
        if name in nonnegative:
            v = raw[:, i]/span[i]
            raw[:, i] = span[i]*np.where(beta*v > 20, v, np.logaddexp(0, beta*v)/beta)
        if name == "RH":
            raw[:, i] = np.clip(raw[:, i], 0, 100)
        if name == "TCC":
            raw[:, i] = np.clip(raw[:, i], 0, 1)
    pos = {name: i for i, name in enumerate(names)}
    ws = np.sqrt(raw[:, pos["U10"]]**2+raw[:, pos["V10"]]**2+np.float32(1e-12))
    di = raw[:, pos["BLH"]]*ws
    ri = raw[:, pos["NO2"]]+raw[:, pos["MDA8"]]
    full = np.column_stack([raw, ws, di, ri])
    return (full-minimum)/span, full


def gan_numpy_critic(context, fake, labels, seasons, state, season_on):
    s = {name: tensor_numpy(value) for name, value in state.items()}
    season = np.asarray(seasons, np.float32) if season_on else np.zeros_like(seasons, dtype=np.float32)
    z = np.concatenate([np.asarray(context).reshape(len(context), -1), fake,
                        s["embedding.weight"][np.asarray(labels, int)], season], 1)
    keys = sorted([name[:-7] for name in s if name.startswith("net.") and name.endswith(".weight")],
                  key=lambda name: int(name.split(".")[1]))
    for i, name in enumerate(keys):
        z = z @ s[name+".weight"].T+s[name+".bias"]
        if i < len(keys)-1:
            z = np.maximum(z, 0)
    return (z*s["weights"]).sum(1)


def gan_numpy_losses(fake, actual, train_std, peak_scaled, weights, cfg,
                     critic_scores, warmup, physics_on):
    fake, actual, train_std, weights = [np.asarray(a, np.float32) for a in (fake, actual, train_std, weights)]
    diff = np.abs(fake-actual)
    smooth = np.where(diff < 1, .5*diff**2, diff-.5)
    rec = float((smooth*weights).sum(1).mean())
    moments = float((((fake.mean(0)-actual.mean(0))**2)*weights).sum()
                    + (((fake.std(0)-actual.std(0))**2)*weights).sum())
    y = fake[:, 0]
    def covariance(index):
        z = fake[:, index]
        return float(((y-y.mean())*(z-z.mean())).mean()/(train_std[0]*train_std[index]))
    di, ri = covariance(19), covariance(20)
    peak = float(np.maximum(y-peak_scaled, 0).astype(np.float32).__pow__(2).mean())
    diffusion = max(di-cfg["covariance_tolerance"], 0.)
    chemistry = max(-ri-cfg["covariance_tolerance"], 0.)
    adv = 0. if warmup else -float(np.asarray(critic_scores).mean())
    physics = cfg["physics_weight"]*(diffusion+chemistry) if physics_on else 0.
    total = rec if warmup else (adv+cfg["reconstruction_weight"]*rec
                               +cfg["moment_weight"]*moments+cfg["peak_weight"]*peak+physics)
    return dict(loss=total, reconstruction=rec, moments=moments, adversarial=adv,
                peak=peak, diffusion=diffusion, chemistry=chemistry, cov_di=di, cov_ri=ri)


def classification(raw, centers, info, full_names):
    positions = [full_names.index(name) for name in info["features"]]
    minimum, span = np.asarray(info["feature_minimum"]), np.asarray(info["feature_span"])
    a = (np.asarray(raw)[:, positions]-minimum)/span
    b = (centers[info["features"]].to_numpy(float)-minimum)/span
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    similarity = np.exp(-.5*((raw[:, 0, None]-centers.PM25.to_numpy(float))/info["sigma_y"])**2)*(a @ b.T)
    return similarity.argmax(1)


def independently_capped_quotas(counts, total):
    """Independent explicit capped largest-remainder allocation."""
    count = np.asarray(counts, float)
    capacity = np.minimum(total, np.floor(3*count)).astype(int)
    result = np.zeros(len(count), int)
    while result.sum() < total:
        active = np.flatnonzero(result < capacity)
        remaining = total-int(result.sum())
        ideal = remaining*(1/count[active])/(1/count[active]).sum()
        floors = np.floor(ideal).astype(int)
        increments = np.minimum(floors, capacity[active]-result[active])
        result[active] += increments
        if result.sum() == total:
            break
        if (floors > increments).any():
            continue
        order = np.argsort(-(ideal-floors), kind="stable")
        order = active[order]
        order = order[result[order] < capacity[order]]
        result[order[:total-int(result.sum())]] += 1
    return result


def audit_prepared(out=OUT):
    protocol_file = js(out/"protocol_before_training.json")
    protocol = protocol_file["protocol"]
    assert protocol["fit_start"] == "2015-03-01" and protocol["fit_end"] == "2021-02-21"
    assert protocol["inner_validation"] == ["2021-03-01", "2022-02-28"]
    assert protocol["gap_days"] == 7 and protocol["seeds"] == list(SEEDS)
    assert protocol["arms"] == list(ARMS) and protocol["GAN_arms"] == list("CDEF")
    assert protocol["planned_GAN_fits"] == 12 and protocol["planned_MLP_fits"] == 18
    assert protocol["no_RankSim"] and protocol["no_predictor_season_feature"]
    assert protocol["no_new_outer_numeric_rows"] and protocol["exploratory"]
    reference = js(out/"training_reference.json")
    split = js(out/"split.json")
    meta = js(out/"gan_metadata.json")
    a, validation, bundle = [npz(out/name) for name in
        ("training_arrays.npz", "validation_arrays.npz", "gan_training_bundle.npz")]
    names, primitive, full = reference["feature_names"], meta["primitive_names"], meta["full_names"]
    assert len(names) == 26 and len(primitive) == 18 and full == primitive+["WS", "DI", "RI_proxy"]
    assert names[:20] == full[1:] and len(full) == 21
    assert split["inner_fit_end"] == "2021-02-21" and split["n_inner_fit"] == 2178
    assert split["inner_validation_start"] == "2021-03-01" and split["inner_validation_end"] == "2022-02-28"
    assert split["gap_days"] == 7 and split["n_inner_validation"] == 365
    assert meta["n_real"] == 2178 and meta["n_train_prefix"] == 2185 and meta["n_requested"] == 109
    assert meta["train_end"] == "2021-02-21" and meta["maximum_context_date"] == "2021-02-20"
    old = npz(OLD/"training_arrays.npz")
    for name, value in old.items():
        close(a[name], value, 0, 0)
    assert sha(track(out/"validation_arrays.npz")) == sha(track(OLD/"validation_arrays.npz"))
    assert validation["dates"][0] == "2021-03-01" and validation["dates"][-1] == "2022-02-28"
    assert len(validation["dates"]) == 365
    assert pd.to_datetime(validation["dates"]).to_series().diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    close(a["endpoint_ids"], np.arange(7, 2185), 0, 0)
    source = track(ROOT/"data/supplied_data.csv")
    assert sha(source) == "02996876b44b84ee42cb8a2d99e9ceeb30602fb1c278cd7d369ffcb4fd760426"
    # A bounded raw prefix independently verifies source, temporal alignment,
    # feature identities and the seven prior days needed by the first target.
    frame = pd.read_csv(source, nrows=2185, float_precision="round_trip")
    dates = pd.to_datetime(frame.Date.astype(str), format="%Y%m%d")
    assert len(frame) == 2185 and dates.iloc[0] == pd.Timestamp("2015-03-01")
    assert dates.iloc[-1] == pd.Timestamp("2021-02-21") and dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    frame["RH"] = frame.RH.clip(0, 100)
    frame["WS"] = np.hypot(frame.U10, frame.V10)
    frame["DI"] = frame.BLH*frame.WS
    frame["RI_proxy"] = frame.NO2+frame.MDA8
    for lag in (1, 2, 3):
        frame[f"PM25_lag{lag}"] = frame.PM25.shift(lag)
    past = frame.PM25.shift(1)
    frame["PM25_past_mean3"] = past.rolling(3, min_periods=3).mean()
    frame["PM25_past_mean7"] = past.rolling(7, min_periods=7).mean()
    frame["PM25_past_std7"] = past.rolling(7, min_periods=7).std(ddof=0)
    eligible = frame.iloc[7:]
    close(a["X_raw"], eligible[names].to_numpy(float), 0, 0)
    close(a["y_raw"], eligible.PM25.to_numpy(float), 0, 0)
    np.testing.assert_array_equal(a["dates"], dates.iloc[7:].dt.strftime("%Y-%m-%d").to_numpy())
    scaler_mean_error = close(a["X_mean"], a["X_raw"].mean(0), 1e-10, 1e-13)
    scaler_std_error = close(a["X_std"], a["X_raw"].std(0), 1e-10, 1e-13)
    close(a["X_normalized"], (a["X_raw"]-a["X_mean"])/a["X_scale"], 0, 0)
    r = reference["reference"]
    close(r["y_min"], a["y_raw"].min(), 0, 0)
    close(r["y_max"], a["y_raw"].max(), 0, 0)
    close(r["y_mean"], a["y_raw"].mean(), 0, 0)
    close(a["y_normalized"], (a["y_raw"]-r["y_min"])/r["y_span"], 0, 0)
    raw = eligible[full].to_numpy(float)
    minimum, span = raw.min(0), np.maximum(np.ptp(raw, axis=0), 1e-8)
    close(bundle["train_full"], raw, 0, 0)
    close(bundle["minimum"], minimum, 0, 0)
    close(bundle["span"], span, 0, 0)
    close(bundle["real"], ((raw-minimum)/span).astype(np.float32), 0, 0)
    contexts = np.stack([frame.iloc[i-7:i][primitive].to_numpy(float) for i in a["endpoint_ids"]])
    close(bundle["context_raw"], contexts, 0, 0)
    close(bundle["context"], ((contexts-minimum[:18])/span[:18]).astype(np.float32), 0, 0)
    previous = frame[full].to_numpy(float)[a["endpoint_ids"]-1]
    close(bundle["previous_full"], previous, 0, 0)
    differences = raw-previous
    differences[:, 0] = np.log1p(raw[:, 0])-np.log1p(previous[:, 0])
    lo, hi = differences.min(0), differences.max(0)
    tolerance = 1e-6*np.maximum.reduce([abs(lo), abs(hi), hi-lo, np.ones(21)])
    for name, expected in (("bounds_lo", lo), ("bounds_hi", hi), ("tolerance", tolerance)):
        close(bundle[name], expected, 0, 0)
    month = dates.iloc[7:].dt.month
    seasons = np.column_stack([month.isin((10, 11, 12, 1, 2, 3)), month.isin((4, 5, 6, 7, 8, 9))]).astype(np.float32)
    close(bundle["seasons"], seasons, 0, 0)
    info, patent_info = js(out/"AP_bridge.json"), js(out/"AP_patent_reference.json")
    labels_file, centers = csv(out/"eligible_training_clusters.csv"), csv(out/"cluster_centers.csv")
    labels = bundle["labels"]
    close(labels, labels_file.cluster.to_numpy(int), 0, 0)
    close(labels_file.endpoint_id.to_numpy(int), a["endpoint_ids"], 0, 0)
    np.testing.assert_array_equal(labels_file.date.to_numpy(str), a["dates"])
    counts = np.bincount(labels)
    close(counts, info["counts"], 0, 0)
    assert info["features"] == full[1:] and info["eligible_only"]
    close(info["B"], 1-((counts-counts.mean())**2).mean()/counts.mean()**2, 1e-15, 1e-15)
    assert info["expansion_triggered"] == (info["B"] < .6)
    assert patent_info["original_rule_output"] == ("augment" if patent_info["clustering"]["B"] < .6 else "no_augmentation")
    close(centers[full].to_numpy(float), raw[np.asarray(info["center_indices"], int)], 0, 0)
    np.testing.assert_array_equal(pd.to_datetime(centers.date).to_numpy(),
                                  dates.iloc[7:].iloc[info["center_indices"]].to_numpy())
    # Rebuild the actual float32 AP similarity/preference, without fitting a
    # second unsupervised model or importing the training implementation.
    env = eligible[full[1:]].to_numpy(np.float32)
    env_min, env_span = env.min(0), np.maximum(np.ptp(env, axis=0), 1e-8)
    close(info["feature_minimum"], env_min, 0, 0)
    close(info["feature_span"], env_span, 0, 0)
    env = (env-env_min)/env_span
    env /= np.maximum(np.linalg.norm(env, axis=1, keepdims=True), 1e-8)
    ay = raw[:, 0].astype(np.float32)
    sigma = max(float(ay.std()), 1e-6)
    similarity = np.exp(-.5*((ay[:, None]-ay[None, :])/sigma)**2)*(env @ env.T)
    arng = np.random.default_rng(19)
    i, j = arng.integers(len(ay), size=(2, 100000))
    preference = float(np.quantile(similarity[i[i != j], j[i != j]], .1))
    close(info["sigma_y"], sigma, 0, 0)
    close(info["preference"], preference, 1e-7, 1e-7)
    inferred = classification(raw, centers, info, full)
    close(inferred, labels, 0, 0)
    close(bundle["class_means"], np.stack([bundle["real"][labels == c, :18].mean(0) for c in range(len(counts))]), 0, 0)
    quotas = independently_capped_quotas(counts, 109)
    close(bundle["quotas"], quotas, 0, 0)
    close(meta["quotas"], quotas, 0, 0)
    high = frame.PM25.gt(75)
    high_runs = (high & ~high.shift(1, fill_value=False)).cumsum().where(high, -1).to_numpy()
    plan_checks = []
    for seed in SEEDS:
        shared = out/f"shared/seed_{seed}"
        plan = npz(shared/"candidate_plan.npz")
        orders = npz(shared/"training_plan.npz")
        source_rng = np.random.default_rng(seed+811)
        positions = np.concatenate([source_rng.choice(np.flatnonzero(labels == c), int(q), replace=True)
                                    for c, q in enumerate(quotas) if q])
        close(plan["source_positions"], positions, 0, 0)
        close(plan["context_ids"], a["endpoint_ids"][positions], 0, 0)
        close(plan["requested_AP"], labels[positions], 0, 0)
        close(plan["seasons"], seasons[positions], 0, 0)
        close(plan["source_high_run"], high_runs[a["endpoint_ids"][positions]], 0, 0)
        expected_noise = np.random.default_rng(seed+190017).standard_normal((109, 64, 8)).astype(np.float32)
        close(plan["noise"], expected_noise, 0, 0)
        old_orders = npz(OLD/f"seed_{seed}/shared_orders.npz")["epoch_permutations"]
        close(orders["real_orders"], old_orders, 0, 0)
        aux_rng = np.random.default_rng(seed+170017)
        close(orders["aux_orders"], np.stack([aux_rng.permutation(109) for _ in range(200)]), 0, 0)
        for order in orders["real_orders"]:
            close(np.sort(order), np.arange(2178), 0, 0)
        for order in orders["aux_orders"]:
            close(np.sort(order), np.arange(109), 0, 0)
        assert sha(track(shared/"predictor_initial.pt")) == sha(track(OLD/f"seed_{seed}/shared_initial_state.pt"))
        plan_checks.append(dict(seed=seed, slots=109, candidates_per_slot=64,
                                source_contexts=int(len(np.unique(positions))), valid=True))
    frozen = js(out/"source_hashes.json") if (out/"source_hashes.json").exists() else js(out/"prepared_source_hashes.json")
    for name, digest in frozen.items():
        assert sha(track(name)) == digest, name
    return dict(passed=True, raw_source_numeric_rows_read=2185,
                raw_source_maximum_numeric_date="2021-02-21", saved_validation_maximum_numeric_date="2022-02-28",
                new_network_fits=0, new_AP_fits=0, optimizer_steps=0,
                n_real=2178, n_requested=109, AP_bridge_clusters=len(counts),
                bridge_B=info["B"], original_selected_B=patent_info["clustering"]["B"],
                original_rule_trigger=patent_info["clustering"]["expansion_triggered"],
                all_raw_features_histories_and_plans_exact=True,
                saved_scalers_exact_old_values=True,
                independent_scaler_mean_max_abs_error=scaler_mean_error,
                independent_scaler_std_max_abs_error=scaler_std_error,
                reduction_order_tolerance=dict(atol=1e-10, rtol=1e-13), plans=plan_checks), a, validation, bundle, meta, info


def states_equal(a, b):
    assert set(a) == set(b)
    for name in a:
        close(tensor_numpy(a[name]), tensor_numpy(b[name]), 0, 0)


def gan_optimizer_update_check(witness, cfg):
    """Independent NumPy clipping and general-step Adam update/moments.

    The saved GAN gradients are used here; this checks optimizer arithmetic,
    not an independent symbolic derivation of the full LSTM/GAN gradient.
    """
    gradients = {name: tensor_numpy(value).astype(np.float64)
                 for name, value in witness["gradients_before_clip"].items()}
    norm = float(np.sqrt(sum(np.sum(value**2) for value in gradients.values())))
    norm_error = close(witness["gradient_norm_before_clip"], norm, 1e-5, 1e-5)
    coefficient = min(1., cfg["gradient_clip_norm"]/(norm+1e-6))
    group = witness["optimizer_before"]["param_groups"][0]
    assert group["lr"] == cfg["learning_rate"] and list(group["betas"]) == cfg["adam_betas"]
    assert group["weight_decay"] == 0 and not group["amsgrad"]
    ids = group["params"]
    assert len(ids) == len(gradients)
    beta1, beta2 = group["betas"]
    errors = dict(clip=0., parameter=0., moment=0.)
    before_optimizer, after_optimizer = witness["optimizer_before"]["state"], witness["optimizer_after"]["state"]
    for name, identifier in zip(gradients, ids):
        gradient = gradients[name]*coefficient
        errors["clip"] = max(errors["clip"], close(tensor_numpy(witness["gradients_after_clip"][name]), gradient, 1e-6, 2e-5))
        prior = before_optimizer.get(identifier)
        if prior is None:
            step, mean, square = 0, np.zeros_like(gradient), np.zeros_like(gradient)
        else:
            step = int(float(prior["step"]))
            mean, square = tensor_numpy(prior["exp_avg"]).astype(float), tensor_numpy(prior["exp_avg_sq"]).astype(float)
        step += 1
        mean = beta1*mean+(1-beta1)*gradient
        square = beta2*square+(1-beta2)*gradient**2
        parameter = tensor_numpy(witness["before"][name]).astype(float)
        expected = parameter-group["lr"]*(mean/(1-beta1**step))/(np.sqrt(square/(1-beta2**step))+group["eps"])
        errors["parameter"] = max(errors["parameter"], close(tensor_numpy(witness["after"][name]), expected, 2e-7, 2e-6))
        saved = after_optimizer[identifier]
        assert int(float(saved["step"])) == step
        errors["moment"] = max(errors["moment"], close(tensor_numpy(saved["exp_avg"]), mean, 1e-7, 2e-5),
                               close(tensor_numpy(saved["exp_avg_sq"]), square, 1e-7, 2e-5))
    return dict(independent_gradient_clip_norm_abs_error=norm_error,
                independent_gradient_clip_max_abs_error=errors["clip"],
                independent_Adam_update_max_abs_error=errors["parameter"],
                independent_Adam_moment_max_abs_error=errors["moment"],
                GAN_gradient_symbolically_rederived=False)


def audit_gan(folder, bundle, arm, seed):
    reference, audit = js(folder/"training_reference.json"), js(folder/"fit_audit.json")
    cfg = reference["config"]
    assert cfg["warmup_epochs"] == 20 and cfg["adversarial_epochs"] == 80
    assert cfg["batch_size"] == 256 and cfg["critic_steps"] == 3
    assert cfg["learning_rate"] == .0002 and cfg["adam_betas"] == [.5, .9]
    assert cfg["dropout"] == .1 and cfg["physics_weight"] == cfg["peak_weight"] == .2
    assert cfg["moment_weight"] == 5 and cfg["reconstruction_weight"] == 2
    assert reference["season_on"] == (arm in "EF") and reference["physics_on"] == (arm in "DF")
    assert reference["natural_empirical_training"] and not reference["quota_reweighted_training"]
    assert reference["n"] == 2178 and reference["n_classes"] == 34
    assert audit["completed"] and audit["actual_generator_fits"] == 1
    assert audit["generator_updates"] == 900 and audit["critic_updates"] == 2160
    assert audit["validation_rows_seen"] == audit["source_csv_reads"] == 0
    assert audit["n_train_rows"] == 2178 and audit["checkpoint_rule"] == "final epoch only"
    assert audit["parameter_count_generator"] == 28258 and audit["parameter_count_critic"] == 17317
    assert audit["initial_state_sha256"] == sha(track(folder/"initial_state.pt"))
    assert audit["shared_plan_sha256"] == sha(track(folder/"shared_plan.npz"))
    assert audit["model_sha256"] == sha(track(folder/"model.pt"))
    close(reference["minimum"], bundle["minimum"], 0, 0)
    close(reference["span"], bundle["span"], 0, 0)
    std = np.maximum(bundle["real"].std(0), 1e-5)
    close(reference["train_std_population_clamped"], std, 1e-6, 1e-6)
    plan = npz(folder/"shared_plan.npz")
    rng = np.random.default_rng(seed+901017)
    expected_orders = np.stack([rng.permutation(2178) for _ in range(100)])
    expected_draws = rng.integers(1, 2**31-1, size=(100, 9, 4, 2), dtype=np.int64)
    expected_alpha = rng.integers(1, 2**31-1, size=(100, 9, 3), dtype=np.int64)
    close(plan["epoch_permutations"], expected_orders, 0, 0)
    close(plan["noise_dropout_seeds"], expected_draws, 0, 0)
    close(plan["interpolation_seeds"], expected_alpha, 0, 0)
    initial = checkpoint(folder/"initial_state.pt")
    saved = checkpoint(folder/"model.pt")
    witnesses = []
    for phase, expected_epoch, file in (("warmup", 1, "first_generator_update_witness.pt"),
                                        ("adversarial", 21, "first_adversarial_generator_update_witness.pt")):
        witness = checkpoint(folder/file)
        assert witness["phase"] == phase and witness["epoch"] == expected_epoch and witness["batch"] == 0
        ids = plan["epoch_permutations"][expected_epoch-1, :256]
        close(tensor_numpy(witness["ids"]), ids, 0, 0)
        for name, source in (("context", "context"), ("actual", "real"), ("labels", "labels"), ("seasons", "seasons")):
            close(tensor_numpy(witness[name]), bundle[source][ids], 0, 0)
        noise_seed, dropout_seed = plan["noise_dropout_seeds"][expected_epoch-1, 0, 3]
        assert witness["noise_seed"] == noise_seed and witness["dropout_seed"] == dropout_seed
        trng = torch.Generator(device="cpu").manual_seed(int(noise_seed))
        close(tensor_numpy(witness["noise"]), torch.randn((256, 8), generator=trng).numpy(), 0, 0)
        if phase == "warmup":
            states_equal(witness["before"], initial["generator"])
        primitive = gan_numpy_generator(tensor_numpy(witness["context"]), tensor_numpy(witness["noise"]),
            tensor_numpy(witness["labels"]), tensor_numpy(witness["seasons"]), witness["before"],
            reference["season_on"], cfg["dropout"], dropout_seed)
        fake, raw = gan_numpy_map(primitive, reference["minimum"], reference["span"],
                                  reference["primitive_names"], cfg["positive_beta"])
        scores = gan_numpy_critic(tensor_numpy(witness["context"]), fake, tensor_numpy(witness["labels"]),
                                  tensor_numpy(witness["seasons"]), witness["critic_before_generator"], reference["season_on"])
        numerical = gan_numpy_losses(fake, tensor_numpy(witness["actual"]), reference["train_std_population_clamped"],
                                    reference["peak_scaled"], reference["target_weights"], cfg, scores,
                                    phase == "warmup", reference["physics_on"])
        errors = {}
        for name, expected in numerical.items():
            actual = witness[name] if name in witness else witness["penalties"][name]
            errors[name] = close(actual, expected, 2e-6, 2e-5)
        witnesses.append(dict(phase=phase, epoch=expected_epoch, NumPy_objective_errors=errors,
                              **gan_optimizer_update_check(witness, cfg)))
    history = csv(folder/"training_history.csv")
    assert len(history) == 100
    close(history.epoch, np.arange(1, 101), 0, 0)
    assert (history.phase.iloc[:20] == "warmup").all() and (history.phase.iloc[20:] == "adversarial").all()
    assert history.n_rows.eq(2178).all() and history.n_batches.eq(9).all()
    expected_loss = (history.adversarial+2*history.reconstruction+5*history.moments+.2*history.peak
                     +(.2*(history.diffusion+history.chemistry) if arm in "DF" else 0))
    close(history.generator_total.iloc[:20], history.reconstruction.iloc[:20], 1e-7, 1e-6)
    close(history.generator_total.iloc[20:], expected_loss.iloc[20:], 2e-6, 2e-5)
    return dict(seed=seed, arm=arm, passed=True, generator_updates=900, critic_updates=2160,
                softpeak_positive_adversarial_batches=audit["softpeak_positive_adversarial_batches"],
                witnesses=witnesses), initial, saved, plan


def domain_and_acceptance(raw, source_positions, requested, bundle, meta, info, centers):
    raw = np.asarray(raw, float)
    finite = np.isfinite(raw).all(1)
    full = meta["full_names"]
    pos = {name: i for i, name in enumerate(full)}
    nonnegative = [pos[name] for name in ("PM25", "MDA8", "NO2", "BLH", "SLP", "SSR", "T2m", "TP")]
    domain = finite & (raw[:, nonnegative] >= 0).all(1)
    domain &= (raw[:, pos["RH"]] >= 0)&(raw[:, pos["RH"]] <= 100)
    domain &= (raw[:, pos["TCC"]] >= 0)&(raw[:, pos["TCC"]] <= 1)
    ws = np.hypot(raw[:, pos["U10"]], raw[:, pos["V10"]])
    di, ri = raw[:, pos["BLH"]]*ws, raw[:, pos["NO2"]]+raw[:, pos["MDA8"]]
    identities = (np.isclose(raw[:, pos["WS"]], ws, rtol=2e-6, atol=1e-5)
                  &np.isclose(raw[:, pos["DI"]], di, rtol=2e-6, atol=.02)
                  &np.isclose(raw[:, pos["RI_proxy"]], ri, rtol=2e-6, atol=.001))
    peak = raw[:, 0] <= meta["maximum"]
    inferred = np.full(len(raw), -1, np.int64)
    inferred[finite] = classification(raw[finite], centers, info, full)
    ap = inferred == requested
    previous = bundle["previous_full"][source_positions]
    change = raw-previous
    change[:, 0] = np.log1p(np.maximum(raw[:, 0], 0))-np.log1p(previous[:, 0])
    history = ((change >= bundle["bounds_lo"]-bundle["tolerance"])
               &(change <= bundle["bounds_hi"]+bundle["tolerance"])).all(1)
    accepted = finite & domain & identities & peak & ap & history
    return dict(finite=finite, domain=domain, identities=identities, peak=peak,
                AP=ap, history=history, inferred_AP=inferred, accepted=accepted)


def audit_generation(out, a, bundle, meta, info):
    centers = csv(out/"cluster_centers.csv")
    summary = csv(out/"generation_summary.csv")
    assert len(summary) == 15 and not summary.duplicated(["seed", "arm"]).any()
    freeze = js(out/"all_generation_frozen.json")
    assert freeze["rows"] == 15 and freeze["all_candidates_before_predictor_validation"]
    for name, digest in freeze["files"].items():
        assert sha(track(name)) == digest
    checks = []
    for seed in SEEDS:
        plan = npz(out/f"shared/seed_{seed}/candidate_plan.npz")
        for arm in "BCDEF":
            folder = out/f"generation/seed_{seed}/arm_{arm}"
            quality = js(folder/"quality.json")
            assert quality["n_requested"] == 109 and quality["no_DI_RI_sign_filter"]
            assert quality["maximum_source_context_date"] == "2021-02-20"
            candidates = npz(folder/"candidate_audit.npz")
            bank = npz(folder/"accepted.npz")
            trials = 1 if arm == "B" else 64
            repeated = np.repeat(plan["source_positions"], trials)
            requested = np.repeat(plan["requested_AP"], trials)
            assert candidates["raw"].shape == (109*trials, 21)
            close(candidates["source_positions"], repeated, 0, 0)
            raw_error = 0.
            if arm == "B":
                close(candidates["raw"], bundle["train_full"][repeated], 0, 0)
            else:
                saved = checkpoint(out/f"gan/seed_{seed}/arm_{arm}/model.pt")
                generated = []
                for begin in range(0, len(repeated), 256):
                    ids = repeated[begin:begin+256]
                    noise = plan["noise"].reshape(-1, 8)[begin:begin+256]
                    latent = gan_numpy_generator(bundle["context"][ids], noise, bundle["labels"][ids],
                        bundle["seasons"][ids], saved["generator"], arm in "EF", .1, None)
                    _, part = gan_numpy_map(latent, bundle["minimum"], bundle["span"],
                                            meta["primitive_names"], saved["config"]["positive_beta"])
                    generated.append(part)
                # Physical quantities have different magnitudes. Float32 LSTM
                # gates and dense BLAS reductions have a documented tolerance;
                # exact acceptance is independently recomputed from saved raw.
                raw_error = close(candidates["raw"], np.concatenate(generated), .05, 2e-5)
            acceptance = domain_and_acceptance(candidates["raw"], repeated, requested, bundle, meta, info, centers)
            for name, expected in acceptance.items():
                close(candidates[name], expected, 0, 0)
            passed = acceptance["accepted"].reshape(109, trials)
            chosen = np.where(passed.any(1), passed.argmax(1), -1)
            close(candidates["chosen_trial"], chosen, 0, 0)
            valid = chosen >= 0
            selected = np.flatnonzero(valid)*trials+chosen[valid]
            close(bank["full_raw"], candidates["raw"][selected], 0, 0)
            close(bank["y_raw"], candidates["raw"][selected, 0], 0, 0)
            close(bank["source_positions"], plan["source_positions"][valid], 0, 0)
            for name in ("context_ids", "requested_AP", "source_high_run"):
                close(bank[name], plan[name][valid], 0, 0)
            close(bank["chosen_trial"], chosen[valid], 0, 0)
            expected_x = np.concatenate([bank["full_raw"][:, 1:], a["X_raw"][bank["source_positions"], -6:]], 1)
            close(bank["X_raw"], expected_x, 0, 0)
            assert quality["qualified"] == quality["quota_complete"] == bool(valid.all())
            assert quality["n_accepted"] == int(valid.sum())
            assert quality["candidates"] == len(repeated)
            assert quality["peak_rejections"] == int((~acceptance["peak"]).sum())
            assert quality["AP_rejections"] == int((~acceptance["AP"]).sum())
            assert quality["history_rejections"] == int((~acceptance["history"]).sum())
            checks.append(dict(seed=seed, arm=arm, qualified=bool(valid.all()),
                               n_accepted=int(valid.sum()), n_candidates=len(repeated),
                               NumPy_float32_raw_max_abs_error=raw_error,
                               all_acceptance_masks_first_indices_and_predictor_rows_exact=True))
    return checks


def high_runs(values):
    mask = np.asarray(values) > 75
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1).tolist(), (np.flatnonzero(edges == -1)-1).tolist()))


def independent_event_metrics(dates, y, prediction):
    observed, estimated = high_runs(y), high_runs(prediction)
    observed_peaks = [lo+int(np.argmax(y[lo:hi+1])) for lo, hi in observed]
    estimated_peaks = [lo+int(np.argmax(prediction[lo:hi+1])) for lo, hi in estimated]
    n, m = len(observed), len(estimated)
    cost = np.full((n, m+n), 1e9)
    for i, (lo, hi) in enumerate(observed):
        cost[i, m+i] = 10000
        for j, (left, right) in enumerate(estimated):
            if right >= max(0, lo-1) and left <= min(len(y)-1, hi+1):
                cost[i, j] = abs(estimated_peaks[j]-observed_peaks[i])+j*1e-7
    pairs = {i: j for i, j in zip(*linear_sum_assignment(cost)) if j < m and cost[i, j] < 10000}
    rows = []
    for i, ((lo, hi), peak) in enumerate(zip(observed, observed_peaks)):
        j = pairs.get(i)
        ppeak = estimated_peaks[j] if j is not None else None
        rows.append(dict(event_id=i, observed_start=str(dates[lo]), observed_end=str(dates[hi]),
            observed_peak_date=str(dates[peak]), observed_peak=float(y[peak]),
            prediction_at_observed_peak=float(prediction[peak]), amplitude_error_at_observed_peak=float(prediction[peak]-y[peak]),
            matched=j is not None, predicted_event_id=j,
            predicted_peak_date=str(dates[ppeak]) if j is not None else None,
            predicted_peak=float(prediction[ppeak]) if j is not None else None,
            peak_offset_days=int(ppeak-peak) if j is not None else None))
    amplitude = np.asarray([row["amplitude_error_at_observed_peak"] for row in rows])
    offsets = [abs(row["peak_offset_days"]) for row in rows if row["matched"]]
    stats = dict(n_observed_events=n, n_predicted_events=m, n_matched_events=len(pairs),
        n_missed_events=n-len(pairs), n_false_predicted_events=m-len(pairs),
        event_peak_amplitude_rmse=float(np.sqrt(np.mean(amplitude**2))) if n else None,
        matched_peak_time_absolute_error_sum=sum(offsets), matched_peak_time_mae=float(np.mean(offsets)) if offsets else None)
    return rows, stats


def audit_predictor(folder, arm, seed, a, validation):
    fit = js(folder/"fit_audit.json")
    assert fit["status"] == "completed" and fit["actual_new_fits"] == 1
    assert fit["epochs"] == 200 and fit["optimizer_steps"] == 1800
    initial = checkpoint(OUT/f"shared/seed_{seed}/predictor_initial.pt")
    orders = npz(OUT/f"shared/seed_{seed}/training_plan.npz")
    witness = checkpoint(folder/"first_update_witness.pt")
    states_equal(witness["before"], initial)
    ids = orders["real_orders"][0, :256]
    auxids = np.array_split(orders["aux_orders"][0], 9)[0] if arm != "A" else np.array([], int)
    close(tensor_numpy(witness["real_ids"]), ids, 0, 0)
    close(tensor_numpy(witness["aux_ids"]), auxids, 0, 0)
    close(tensor_numpy(witness["real_X"]), a["X_normalized"][ids], 0, 0)
    close(tensor_numpy(witness["real_y"]), a["y_normalized"][ids], 0, 0)
    r = js(OUT/"training_reference.json")["reference"]
    if arm != "A":
        bank = npz(OUT/f"generation/seed_{seed}/arm_{arm}/accepted.npz")
        ax, ay = (bank["X_raw"]-a["X_mean"])/a["X_scale"], (bank["y_raw"]-r["y_min"])/r["y_span"]
        close(tensor_numpy(witness["aux_X"]), ax[auxids], 0, 0)
        close(tensor_numpy(witness["aux_y"]), ay[auxids], 0, 0)
    else:
        ax, ay = np.empty((0, 26)), np.empty(0)
    xx = np.concatenate([a["X_normalized"][ids], ax[auxids]])
    yy = np.r_[a["y_normalized"][ids], ay[auxids]]
    weights = np.r_[np.ones(len(ids)), np.full(len(auxids), .25)]
    objective, _, _, gradients = positive_forward_gradient(xx, yy, weights, initial)
    objective_error = close(tensor_numpy(witness["objective"]), objective, 1e-12, 1e-12)
    parameters = {name: value for name, value in initial.items() if name in gradients}
    after, moments = first_adam(parameters, gradients)
    gradient_error = update_error = moment_error = 0.
    for name in gradients:
        gradient_error = max(gradient_error, close(tensor_numpy(witness["gradients"][name]), gradients[name], 1e-12, 1e-10))
        update_error = max(update_error, close(tensor_numpy(witness["after"][name]), after[name], 1e-12, 1e-10))
        saved = witness["adam_state"][name]
        assert int(float(saved["step"])) == 1
        for key in ("exp_avg", "exp_avg_sq"):
            moment_error = max(moment_error, close(tensor_numpy(saved[key]), moments[name][key], 1e-12, 1e-10))
    history = csv(folder/"training_history.csv")
    predictions = npz(folder/"validation_trajectory.npz")["raw_predictions"]
    assert len(history) == 200 and predictions.shape == (200, 365)
    assert np.isfinite(predictions).all() and (predictions >= 0).all()
    close(history.epoch, np.arange(1, 201), 0, 0)
    close(history.optimizer_steps, 9*np.arange(1, 201), 0, 0)
    metric_error = 0.
    for i, prediction in enumerate(predictions):
        recalculated = independent_metrics(validation["y_raw"], validation["observed_lag1"], prediction)
        for name, value in recalculated.items():
            if name in history:
                metric_error = max(metric_error, close(history[name].iloc[i], value, 1e-11, 1e-12))
    chosen = int(np.argmin(history.rmse_all.to_numpy(float)))+1
    assert chosen == fit["selected_epoch"]
    old_error = None
    if arm == "A":
        old_predictions = npz(OLD/f"seed_{seed}/MSE/validation_trajectory.npz")["raw_predictions"]
        old_error = close(predictions, old_predictions, 1e-10, 1e-12)
        close(fit["old_A_trajectory_max_abs_error"], old_error, 0, 0)
    vx = (validation["X_raw"]-a["X_mean"])/a["X_scale"]
    checkpoint_error = 0.
    for policy, epoch in (("selected", chosen), ("fixed200", 200)):
        model = checkpoint(folder/policy/"model.pt")
        assert model["epoch"] == epoch and model["arm"] == arm and model["seed"] == seed
        assert model["training_end"] == "2021-02-21" and model["validation_end"] == "2022-02-28"
        states = model["model_state"]
        for name, expected in (("y_min", r["y_min"]), ("y_span", r["y_span"]), ("y_mean", r["y_mean"])):
            close(float(states[name]), expected, 0, 0)
        _, _, forward, _ = positive_forward_gradient(vx, np.zeros(365), np.ones(365), states)
        checkpoint_error = max(checkpoint_error, close(predictions[epoch-1], forward, 1e-10, 1e-12))
        for state in model["optimizer_state"]["state"].values():
            assert int(float(state["step"])) == epoch*9
        table = csv(folder/policy/"predictions.csv")
        np.testing.assert_array_equal(table.date.to_numpy(str), validation["dates"])
        close(table.observed_pm25, validation["y_raw"], 0, 0)
        close(table.observed_lag1, validation["observed_lag1"], 0, 0)
        close(table.predicted_pm25, predictions[epoch-1], 0, 0)
    return dict(seed=seed, arm=arm, selected_epoch=chosen, passed=True,
                objective_max_abs_error=objective_error, independent_positive_MLP_gradient_max_abs_error=gradient_error,
                independent_first_Adam_update_max_abs_error=update_error,
                independent_Adam_moment_max_abs_error=moment_error, trajectory_metrics_max_abs_error=metric_error,
                NumPy_checkpoint_forward_max_abs_error=checkpoint_error, A_old_trajectory_max_abs_error=old_error)


def audit_metrics_events(out, validation):
    table, event_table = csv(out/"validation_metrics.csv"), csv(out/"event_metrics.csv")
    assert len(table) == 12 and not table.duplicated(["seed", "arm", "policy"]).any()
    assert set(table.arm) == set("AB") and set(table.policy) == {"selected", "fixed200"}
    maximum = event_maximum = 0.
    total_events = 0
    for _, record in table.iterrows():
        predictions = csv(record.prediction_path)
        values = predictions.predicted_pm25.to_numpy(float)
        y, lag = validation["y_raw"], validation["observed_lag1"]
        stats = independent_metrics(y, lag, values)
        for name, expected in stats.items():
            if name in table:
                maximum = max(maximum, close(record[name], expected, 1e-11, 1e-12))
        err = values-y
        additional = dict(n=len(y), mae=float(np.abs(err).mean()),
            r2=1-float((err**2).sum())/float(((y-y.mean())**2).sum()),
            false_alarm_count=int(((y <= 75)&(values > 75)).sum()),
            missed_high_count=int(((y > 75)&(values <= 75)).sum()),
            peak_observed=float(y.max()), peak_prediction=float(values[int(y.argmax())]),
            maximum_prediction=float(values.max()))
        for name, expected in additional.items():
            maximum = max(maximum, close(record[name], expected, 1e-11, 1e-12))
        assert record.peak_date == validation["dates"][int(y.argmax())]
        assert record.maximum_prediction_date == validation["dates"][int(values.argmax())]
        expected_global_offset = int((np.datetime64(record.maximum_prediction_date)-np.datetime64(record.peak_date))/np.timedelta64(1, "D"))
        assert record.global_peak_date_offset_days == expected_global_offset
        expected_rows, expected_stats = independent_event_metrics(validation["dates"], y, values)
        for name, expected in expected_stats.items():
            maximum = max(maximum, close(record[name], np.nan if expected is None else expected, 1e-11, 1e-12))
        actual_rows = event_table[(event_table.seed == record.seed)&(event_table.arm == record.arm)&(event_table.policy == record.policy)].sort_values("event_id")
        assert len(actual_rows) == len(expected_rows)
        total_events += len(expected_rows)
        for (_, actual), expected in zip(actual_rows.iterrows(), expected_rows):
            for name, value in expected.items():
                if value is None:
                    assert pd.isna(actual[name])
                elif isinstance(value, str):
                    assert actual[name] == value, (name, actual[name], value)
                else:
                    event_maximum = max(event_maximum, close(actual[name], value, 1e-11, 1e-12))
    assert total_events == len(event_table) == 144
    return dict(evaluation_rows=len(table), event_rows=len(event_table),
                independent_metric_max_abs_error=maximum,
                independent_event_max_abs_error=event_maximum,
                all_observed_runs_including_singletons_and_misses_accounted=True)


def audit_complete():
    assert not (REVIEW/"integrity_audit.json").exists(), "Never overwrite a completed audit"
    track(__file__)
    complete = js(OUT/"run_complete.json")
    assert complete["completed"] and complete["actual_new_GAN_fits"] == 12
    assert complete["actual_new_MLP_fits"] == 6 and complete["evaluation_rows"] == 12
    assert complete["planned_GAN_fits"] == 12 and complete["planned_MLP_fits"] == 18
    assert complete["maximum_numeric_date"] == "2022-02-28" and complete["GAN_maximum_numeric_date"] == "2021-02-21"
    assert complete["outer_numeric_rows_read"] == 0 and complete["sources_unchanged"]
    assert complete["no_adoption"] and complete["inner_screening_only"] and complete["exploratory"]
    assert not complete["screening_passed"]
    prepared, a, validation, bundle, meta, info = audit_prepared()
    fits = csv(OUT/"fit_inventory.csv")
    assert len(fits) == 30 and not fits.duplicated(["seed", "arm", "fit_type"]).any()
    assert len(fits[(fits.fit_type == "GAN")&(fits.status == "completed")]) == 12
    assert len(fits[(fits.fit_type == "MLP")&(fits.status == "completed")]) == 6
    assert len(fits[fits.status == "not_fitted_unqualified_pool"]) == 12
    assert not fits.status.eq("failed").any()
    assert fits.actual_new_fits.sum() == 18
    assert fits.loc[fits.status == "not_fitted_unqualified_pool", "actual_new_fits"].eq(0).all()
    started, all_gan = js(OUT/"training_started.json"), js(OUT/"all_GAN_training_frozen.json")
    assert started["prepared_before_any_fit"] and all_gan["actual_fits"] == all_gan["completed"] == 12
    assert all_gan["no_new_validation_predictions_yet"]
    assert started["protocol_sha256"] == sha(track(OUT/"protocol_before_training.json"))
    preflight = js(OUT/"pretraining_start_failure.json")
    assert preflight["actual_new_GAN_fits"] == preflight["actual_new_MLP_fits"] == 0
    assert not preflight["training_started"] and not preflight["scientific_parameter_change"]
    module_smoke = js(ROOT/"diagnostics/seasonal_conditional_gan_20261017/synthetic_checks.json")
    assert module_smoke["passed"] and module_smoke["synthetic_data_smoke_fits"] == 1
    assert module_smoke["real_data_fits"] == module_smoke["source_csv_reads"] == module_smoke["validation_reads"] == 0
    assert module_smoke["module_sha256"] == sha(track(ROOT/"seasonal_conditional_gan_20261017.py"))
    assert module_smoke["checker_sha256"] == sha(track(ROOT/"check_seasonal_conditional_gan_20261017.py"))
    gan_checks, initial_states, plans, warmup_states = [], {}, {}, {}
    for seed in SEEDS:
        for arm in "CDEF":
            folder = OUT/f"gan/seed_{seed}/arm_{arm}"
            check, initial, _, plan = audit_gan(folder, bundle, arm, seed)
            gan_checks.append(check)
            if seed not in initial_states:
                initial_states[seed], plans[seed] = initial, plan
            else:
                states_equal(initial["generator"], initial_states[seed]["generator"])
                states_equal(initial["critic"], initial_states[seed]["critic"])
                for name in plans[seed]:
                    close(plan[name], plans[seed][name], 0, 0)
            warm = checkpoint(folder/"first_adversarial_generator_update_witness.pt")["before"]
            if arm in "CE":
                warmup_states[(seed, arm)] = warm
            else:
                states_equal(warm, warmup_states[(seed, "C" if arm == "D" else "E")])
    generation_checks = audit_generation(OUT, a, bundle, meta, info)
    assert all(not row["qualified"] for row in generation_checks if row["arm"] in "CDEF")
    assert all(row["qualified"] for row in generation_checks if row["arm"] == "B")
    predictor_checks = []
    for seed in SEEDS:
        for arm in ARMS:
            folder = OUT/f"predictor/seed_{seed}/arm_{arm}"
            if arm in "AB":
                predictor_checks.append(audit_predictor(folder, arm, seed, a, validation))
            else:
                fit = js(folder/"fit_audit.json")
                assert fit["status"] == "not_fitted_unqualified_pool" and fit["actual_new_fits"] == 0
                assert not (folder/"first_update_witness.pt").exists()
                assert not list(folder.rglob("model.pt")) and not list(folder.rglob("predictions.csv"))
    metrics_check = audit_metrics_events(OUT, validation)
    screen = js(OUT/"screening_decision.json")
    assert screen["primary_candidate"] == "F" and screen["primary_policy"] == "selected"
    assert not screen["all_three_passed"] and screen["no_automatic_adoption"] and screen["no_automatic_outer_launch"]
    assert screen["exploratory_same_inner_dates_select_epoch_and_screen_arm"]
    for row in screen["results"]:
        assert not row["qualified"] and not row["passed"] and row["reason"] == "F_pool_unqualified"
    events = [json.loads(line) for line in track(OUT/"progress.jsonl").read_text(encoding="utf-8").splitlines()]
    names = [row["event"] for row in events]
    assert names.count("GAN_training_started") == 1 and names.count("GAN_training_completed") == 12
    assert names.count("generation_completed") == 15 and names.count("predictor_started") == names.count("predictor_completed") == 6
    assert names.count("pilot_complete") == 1 and names[-1] == "pilot_complete"
    last_gan = max(i for i, name in enumerate(names) if name == "GAN_training_completed")
    first_generation = min(i for i, name in enumerate(names) if name == "generation_completed")
    last_generation = max(i for i, name in enumerate(names) if name == "generation_completed")
    first_predictor = min(i for i, name in enumerate(names) if name == "predictor_started")
    assert last_gan < first_generation <= last_generation < first_predictor
    for name, digest in js(OUT/"additional_evaluation_source_hashes.json").items():
        assert sha(track(name)) == digest, name
    frozen = js(OUT/"source_hashes.json")
    for name, digest in frozen.items():
        assert sha(track(name)) == digest, name
    for name in ("run_seasonal_hybrid_pilot_20261017.py", "seasonal_conditional_gan_20261017.py",
                 "check_seasonal_conditional_gan_20261017.py"):
        assert sha(track(ROOT/name)) == sha(track(OUT/"code_snapshot"/name))
    for name, digest in SOURCES.items():
        assert sha(name) == digest, name
    result = dict(status="passed", verified=True, complete=True,
        actual_new_real_data_GAN_fits=12, actual_new_real_data_MLP_fits=6,
        skipped_MLP_unqualified_pools=12, failed_network_fits=0, planned_MLP_fits=18,
        candidate_raw_rows=12*109*64, candidate_auxiliary_real_rows=3*109,
        qualified_GAN_pools=0, qualified_matched_resampling_pools=3,
        evaluated_prediction_rows=12, event_rows=144,
        total_GAN_generator_updates=12*900, total_GAN_critic_updates=12*2160,
        total_MLP_updates=6*1800,
        separately_accounted_module_synthetic_smoke=dict(fits=1, generator_updates=2, critic_updates=3),
        pretraining_protocol_serialization_failure=dict(real_GAN_fits=0, real_MLP_fits=0),
        new_fits_by_independent_auditor=0, new_optimizer_steps_by_independent_auditor=0,
        independent_auditor_new_AP_fits=0,
        maximum_source_numeric_date="2021-02-21", maximum_saved_validation_numeric_date="2022-02-28",
        old_A_trajectory_max_abs_error=max(check["A_old_trajectory_max_abs_error"] or 0. for check in predictor_checks),
        all_source_files_unchanged=True, sources_checked=len(SOURCES),
        prepared=prepared, GAN_checks=gan_checks, generation_checks=generation_checks,
        predictor_checks=predictor_checks, metrics_events=metrics_check,
        no_adoption=True, no_outer_evaluation=True, no_predictive_efficacy_claim_for_unqualified_GAN_arms=True,
        no_claim_all_physical_GAN_formulations_disproven=True,
        interpretation="The fixed 109-slot candidate protocol failed for all GAN arms; no GAN-augmented predictor was fitted. A/B alone cannot establish seasonal/chemistry predictive benefits.",
        GAN_gradient_scope="Independent NumPy forward/objectives and clipping/Adam arithmetic use saved GAN gradients; full GAN/LSTM gradient replay is separately supplied by module checker, not independently symbolically derived here.")
    REVIEW.mkdir(parents=True, exist_ok=True)
    (REVIEW/"independent_source_hashes.json").write_text(json.dumps(SOURCES, ensure_ascii=False, indent=2), encoding="utf-8")
    (REVIEW/"integrity_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    receipt = {key: value for key, value in result.items() if key not in ("prepared", "GAN_checks", "generation_checks", "predictor_checks")}
    receipt.update(audit_path=str((REVIEW/"integrity_audit.json").resolve()),
        audit_sha256=sha(REVIEW/"integrity_audit.json"), auditor_script_sha256=sha(__file__),
        source_hashes_path=str((REVIEW/"independent_source_hashes.json").resolve()))
    (REVIEW/"independent_audit_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return receipt


def forbid_optimizer_step(*args, **kwargs):
    raise AssertionError("Independent auditor must never execute optimizer.step()")


def smoke():
    """Numerical identity checks only; no fitted model or optimizer updates."""
    torch.manual_seed(1729)
    layers = torch.nn.Sequential(torch.nn.Linear(26, 64), torch.nn.ReLU(),
                                 torch.nn.Linear(64, 32), torch.nn.ReLU(),
                                 torch.nn.Linear(32, 1)).double()
    state = {"layers."+name: value.detach().clone() for name, value in layers.state_dict().items()}
    for name, value in dict(offset=-1.1, y_span=262.7972834069917, y_min=2.902716593008295).items():
        state[name] = torch.tensor(value, dtype=torch.float64)
    rng = np.random.default_rng(1729)
    x, y = rng.normal(size=(11, 26)), rng.uniform(size=11)
    maximum = 0.
    for weights in (np.ones(11), np.r_[np.ones(8), np.full(3, .25)]):
        objective, prediction, raw, expected = positive_forward_gradient(x, y, weights, state)
        latent = layers(torch.tensor(x, dtype=torch.float64))[:, 0]+state["offset"]
        raw_t = torch.logaddexp(latent, torch.zeros_like(latent))*state["y_span"]
        prediction_t = (raw_t-state["y_min"])/state["y_span"]
        loss = (torch.tensor(weights)*(prediction_t-torch.tensor(y))**2).sum()/weights.sum()
        close(float(loss.detach()), objective, 1e-13, 1e-12)
        close(prediction_t.detach().numpy(), prediction, 1e-13, 1e-12)
        close(raw_t.detach().numpy(), raw, 1e-12, 1e-12)
        for (name, _), gradient in zip(layers.named_parameters(), torch.autograd.grad(loss, tuple(layers.parameters()))):
            maximum = max(maximum, close(gradient.numpy(), expected["layers."+name], 1e-13, 1e-11))
    ties = np.ones(200); ties[7] = ties[18] = .25
    assert int(np.argmin(ties))+1 == 8
    return dict(passed=True, weighted_positive_MSE_chain_gradient_max_abs_error=maximum,
                earliest_argmin_tie_rule=True, complete_network_fits=0, optimizer_steps=0,
                source_table_numeric_reads=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepared", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(smoke(), ensure_ascii=False, indent=2))
    elif args.prepared:
        torch.optim.Adam.step = forbid_optimizer_step
        with threadpool_limits(limits=1):
            result, *_ = audit_prepared()
        result["source_hashes"] = SOURCES
        REVIEW.mkdir(parents=True, exist_ok=True)
        destination = REVIEW/"prepared_audit.json"
        assert not destination.exists(), "Do not overwrite a completed audit"
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items() if key != "source_hashes"}, ensure_ascii=False, indent=2))
    elif args.audit:
        torch.set_num_threads(1)
        torch.optim.Adam.step = forbid_optimizer_step
        with threadpool_limits(limits=1):
            result = audit_complete()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        parser.error("Choose --smoke, --prepared or --audit")
