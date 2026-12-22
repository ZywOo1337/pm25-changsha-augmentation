"""Patent-guided PM2.5 data augmentation experiment with honest temporal splits.

Input is an extracted CSV, not an edited workbook. This module imports sklearn
before torch to use a consistent OpenMP runtime in the existing Anaconda setup.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time
import warnings

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "16")
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.cluster import AffinityPropagation
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import sklearn
import torch
from torch import nn

from physics import PhysicalMap, balance_index, exact_quotas, physical_penalties

ROOT = Path(__file__).resolve().parent


def dump_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def engineer(data):
    data = data.copy()
    # Two supplied RH values exceed 100 slightly; preserve originals in source CSV.
    data["RH"] = data.RH.clip(0, 100)
    data["WS"] = np.hypot(data.U10, data.V10)
    data["DI"] = data.BLH * data.WS
    data["RI_proxy"] = data.NO2 + data.MDA8
    return data


def fit_feature_selection(train, cfg):
    candidates = [c for c in train.columns if c not in {"Date", "date", "PM25", "anomaly_score"}]
    corr = train[candidates].corrwith(train.PM25)
    selected = [c for c in candidates if abs(corr[c]) >= cfg["correlation_threshold"]]
    forced = ["DI", "RI_proxy"]
    selected = list(dict.fromkeys(selected + forced))
    vif_log = []
    while len(selected) > 2:
        a = train[selected].to_numpy(float)
        a = (a - a.mean(axis=0)) / np.maximum(a.std(axis=0), 1e-8)
        vifs = {}
        for i, c in enumerate(selected):
            x = np.column_stack([np.ones(len(a)), np.delete(a, i, axis=1)])
            fitted = x @ np.linalg.lstsq(x, a[:, i], rcond=None)[0]
            sse = np.square(a[:, i] - fitted).sum()
            vifs[c] = float(1 / max(sse / np.square(a[:, i]).sum(), 1e-10))
        removable = [c for c in selected if c not in forced and vifs[c] > cfg["vif_threshold"]]
        vif_log.append(vifs)
        if not removable:
            break
        selected.remove(max(removable, key=vifs.get))
    return selected, {"correlations_train_only": corr.to_dict(), "vif_iterations": vif_log, "selected": selected, "forced": forced}


def construct_windows(values, length):
    endpoints = np.arange(length, len(values))
    context = np.stack([values[i-length:i] for i in endpoints])
    return context, values[endpoints], endpoints


def cluster_training(train, selected, cfg):
    env = train[selected].to_numpy(np.float32)
    minimum, span = env.min(0), np.maximum(np.ptp(env, axis=0), 1e-8)
    env = (env - minimum) / span
    env_unit = env / np.maximum(np.linalg.norm(env, axis=1, keepdims=True), 1e-8)
    y = train.PM25.to_numpy(np.float32)
    sigma = max(float(y.std()), 1e-6)
    sim = np.exp(-0.5 * np.square((y[:, None] - y[None, :]) / sigma))
    sim *= env_unit @ env_unit.T
    rng = np.random.default_rng(19)
    i, j = rng.integers(len(y), size=(2, 100000))
    preference = float(np.quantile(sim[i[i != j], j[i != j]], cfg["ap_preference_quantile"]))
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", ConvergenceWarning)
        ap = AffinityPropagation(affinity="precomputed", damping=cfg["ap_damping"],
            preference=preference, max_iter=cfg["ap_max_iter"],
            convergence_iter=cfg["ap_convergence_iter"], random_state=19).fit(sim)
    if ap.cluster_centers_indices_ is None or any(issubclass(w.category, ConvergenceWarning) for w in messages):
        raise RuntimeError("AP did not converge. Adjust training-only damping/max_iter explicitly; no silent fallback.")
    centers = ap.cluster_centers_indices_
    order = np.argsort(y[centers])
    relabel = np.empty(len(order), dtype=int)
    relabel[order] = np.arange(len(order))
    labels = relabel[ap.labels_]
    centers = centers[order]
    counts = np.bincount(labels)
    info = {"n_clusters": len(counts), "counts": counts.tolist(), "B": balance_index(counts),
            "expansion_triggered": balance_index(counts) < cfg["imbalance_threshold"],
            "preference": preference, "damping": cfg["ap_damping"], "sigma_y": sigma,
            "n_iter": int(ap.n_iter_), "center_indices": centers.tolist(),
            "feature_minimum": minimum.tolist(), "feature_span": span.tolist()}
    return labels, counts, train.iloc[centers].copy(), info


class Generator(nn.Module):
    def __init__(self, dimensions, cfg, class_means=None):
        super().__init__()
        self.noise_dim = cfg["noise_dim"]
        self.class_conditioning = cfg.get("class_conditioning", False)
        if self.class_conditioning:
            self.embedding = nn.Embedding(cfg["n_classes"], 8)
            self.register_buffer("class_means", torch.as_tensor(class_means, dtype=torch.float32))
        self.lstm = nn.LSTM(dimensions, cfg["hidden_size"], batch_first=True)
        self.output = nn.Sequential(nn.Linear(cfg["hidden_size"] + self.noise_dim + (8 if self.class_conditioning else 0), cfg["hidden_size"]),
            nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden_size"], dimensions))

    def forward(self, context, noise, labels=None):
        _, (hidden, _) = self.lstm(context)
        inputs = [hidden[-1], noise]
        base = context[:, -1]
        if self.class_conditioning:
            if labels is None:
                raise ValueError("Class-conditioned augmentation requires a training cluster label.")
            inputs.append(self.embedding(labels))
            base = self.class_means[labels]
        return base + self.output(torch.cat(inputs, dim=1))


class Critic(nn.Module):
    def __init__(self, context_size, output_size, cfg):
        super().__init__()
        modules = []
        self.class_conditioning = cfg.get("class_conditioning", False)
        if self.class_conditioning:
            self.embedding = nn.Embedding(cfg["n_classes"], 8)
        n = context_size + output_size + (8 if self.class_conditioning else 0)
        for h in cfg["critic_hidden"]:
            modules.extend([nn.Linear(n, h), nn.ReLU()])
            n = h
        modules.append(nn.Linear(n, output_size))
        self.net = nn.Sequential(*modules)
        w = torch.full((output_size,), 0.5 / (output_size - 1))
        w[0] = 0.5
        self.register_buffer("weights", w)

    def forward(self, context, target, labels=None):
        inputs = [context.flatten(1), target]
        if self.class_conditioning:
            inputs.append(self.embedding(labels))
        return (self.net(torch.cat(inputs, dim=1)) * self.weights).sum(dim=1)


def variant_weights(variant, cfg):
    factor = 0.5 if variant == "full_weak" else 1.5 if variant == "full_strong" else 1.0
    all_terms = variant.startswith("full")
    return {"peak": cfg["peak_weight"] * factor if all_terms or variant == "peak" else 0.0,
            "diffusion": cfg["physics_weight"] * factor if all_terms or variant == "diffusion" else 0.0,
            "chemistry": cfg["physics_weight"] * factor if all_terms or variant == "chemistry" else 0.0}


def generator_sampling_weights(labels, class_probabilities=None):
    """Per-row weights whose class mass equals an explicit deployment quota.

    The default preserves uniform class sampling used by previous runs.
    """
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels)
    probabilities = np.ones(len(counts)) if class_probabilities is None else np.asarray(class_probabilities, dtype=float)
    if (len(probabilities) != len(counts) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or probabilities.sum() <= 0
            or np.any((counts == 0) & (probabilities > 0))):
        raise ValueError("Invalid generator class sampling probabilities.")
    return probabilities[labels] / counts[labels]


def train_gan(context, real, mapping, cfg, variant, seed, out, device, labels_train,
              generator_factory=Generator):
    seed_everything(seed)
    class_means = np.stack([real[labels_train==i, :context.shape[2]].mean(0) for i in range(cfg["n_classes"])])
    g = generator_factory(context.shape[2], cfg, class_means).to(device)
    d = Critic(context.shape[1] * context.shape[2], real.shape[1], cfg).to(device)
    x = torch.as_tensor(context, dtype=torch.float32, device=device)
    y = torch.as_tensor(real, dtype=torch.float32, device=device)
    classes = torch.as_tensor(labels_train, dtype=torch.long, device=device)
    sampling_weights = torch.as_tensor(generator_sampling_weights(labels_train,
        cfg.get("gan_class_probabilities")), dtype=torch.float32, device=device)
    train_std = y.std(0, unbiased=False).clamp_min(1e-5)
    target_weights = d.weights
    optg = torch.optim.Adam(g.parameters(), lr=cfg["lr"], betas=(0.0, 0.9))
    optd = torch.optim.Adam(d.parameters(), lr=cfg["lr"], betas=(0.0, 0.9))
    weights = variant_weights(variant, cfg)
    losses = []
    for epoch in range(cfg["pretrain_epochs"] + cfg["epochs"]):
        warmup = epoch < cfg["pretrain_epochs"]
        order = torch.multinomial(sampling_weights,len(x),replacement=True) if cfg.get("gan_class_balanced",False) else torch.randperm(len(x), device=device)
        records = []
        for ids in order.split(cfg["batch_size"]):
            c, actual, regime = x[ids], y[ids], classes[ids]
            if not warmup:
                for _ in range(cfg["critic_steps"]):
                    with torch.no_grad():
                        fake, _ = mapping(g(c, torch.randn(len(c), cfg["noise_dim"], device=device), regime))
                    alpha = torch.rand(len(c), 1, device=device)
                    interpolated = (alpha * actual + (1 - alpha) * fake).requires_grad_(True)
                    scores = d(c, interpolated, regime)
                    gradients = torch.autograd.grad(scores.sum(), interpolated, create_graph=True)[0]
                    gp = (gradients.norm(2, dim=1) - 1).square().mean()
                    ld = d(c, fake, regime).mean() - d(c, actual, regime).mean() + cfg["gradient_penalty"] * gp
                    optd.zero_grad(set_to_none=True)
                    ld.backward()
                    optd.step()
            for param in d.parameters():
                param.requires_grad_(False)
            fake, _ = mapping(g(c, torch.randn(len(c), cfg["noise_dim"], device=device), regime))
            reconstruction = (torch.nn.functional.smooth_l1_loss(fake, actual, reduction="none") * target_weights).sum(1).mean()
            moments = ((fake.mean(0) - actual.mean(0)).square() * target_weights).sum()
            moments += ((fake.std(0, unbiased=False) - actual.std(0, unbiased=False)).square() * target_weights).sum()
            penalties = physical_penalties(fake, train_std, 0, fake.shape[1]-2, fake.shape[1]-1, 1.0,
                cfg["covariance_tolerance"],peak_standardize=cfg.get("peak_standardize",False))
            adversarial = -d(c, fake, regime).mean() if not warmup else fake.new_zeros(())
            physics = sum(weights[k] * penalties[k] for k in weights) if not warmup else fake.new_zeros(())
            lg = reconstruction if warmup else adversarial + cfg["reconstruction_weight"] * reconstruction + cfg["moment_weight"] * moments + physics
            optg.zero_grad(set_to_none=True)
            lg.backward()
            nn.utils.clip_grad_norm_(g.parameters(), 10.0)
            optg.step()
            for param in d.parameters():
                param.requires_grad_(True)
            records.append([float(lg.detach()), float(adversarial.detach()), float(reconstruction.detach()),
                float(penalties["peak"].detach()), float(penalties["diffusion"].detach()), float(penalties["chemistry"].detach())])
        values = np.mean(records, axis=0)
        losses.append(dict(epoch=epoch+1, phase="pretrain" if warmup else "adversarial",
            **dict(zip(["generator_total", "adversarial", "reconstruction", "peak", "diffusion", "chemistry"], values))))
        if (epoch+1) % 10 == 0 or epoch+1 == cfg["pretrain_epochs"]+cfg["epochs"]:
            print(f"{variant} seed={seed} epoch={epoch+1} Lg={values[0]:.4f} peak={values[3]:.4f} DI={values[4]:.4f} RI={values[5]:.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(losses).to_csv(out / "training_losses.csv", index=False)
    torch.save({"generator": g.state_dict(), "critic": d.state_dict(), "physics_weights": weights,
        "config": cfg, "primitive_names": mapping.names, "mapping": mapping.state_dict()}, out / "model.pt")
    g.eval()
    seed_everything(seed+991)
    raw_samples = []
    for ii in np.array_split(np.arange(len(x)), max(1,(len(x)+511)//512)):
        with torch.no_grad():
            _, raw = mapping(g(x[ii],torch.randn(len(ii),cfg["noise_dim"],device=device),classes[ii]))
        raw_samples.append(raw.cpu().numpy())
    diagnostics = pd.DataFrame(np.concatenate(raw_samples),
        columns=getattr(mapping, "full_names", mapping.names+["DI","RI_proxy"]))
    diagnostics.to_csv(out/"unfiltered_generator_samples.csv",index=False)
    dump_json(out/"unfiltered_generator_diagnostics.json", {
        "n":len(diagnostics),"corr_pm_di":float(diagnostics.PM25.corr(diagnostics.DI)),
        "corr_pm_ri_proxy":float(diagnostics.PM25.corr(diagnostics.RI_proxy)),
        "pm_std":float(diagnostics.PM25.std()), "pm_mean":float(diagnostics.PM25.mean()),
        "train_pm_mean":float((real[:,0]*mapping.full_span[0].item()+mapping.full_minimum[0].item()).mean()),
        "peak_exceedance_rate":float((diagnostics.PM25>mapping.full_span[0].item()+mapping.full_minimum[0].item()).mean())})
    return g


def classify_generated(data, selected, centers, info):
    env = (data[selected].to_numpy(float) - np.array(info["feature_minimum"])) / np.array(info["feature_span"])
    center_env = (centers[selected].to_numpy(float) - np.array(info["feature_minimum"])) / np.array(info["feature_span"])
    env /= np.maximum(np.linalg.norm(env, axis=1, keepdims=True), 1e-8)
    center_env /= np.maximum(np.linalg.norm(center_env, axis=1, keepdims=True), 1e-8)
    similarity = np.exp(-0.5 * ((data.PM25.to_numpy()[:, None] - centers.PM25.to_numpy()) / info["sigma_y"]) ** 2)
    similarity *= env @ center_env.T
    return similarity.argmax(1)


def generation_acceptance_mask(frame, inferred, requested_cluster, peak_max=None):
    """Class matching, with an optional explicitly documented hard peak filter."""
    mask = np.asarray(inferred) == requested_cluster
    if peak_max is not None:
        if not np.isfinite(peak_max) or peak_max < 0:
            raise ValueError("Invalid training-only peak maximum.")
        mask &= frame.PM25.to_numpy() <= peak_max
    return mask


def generate_pool(g, mapping, context, eligible_ids, labels, counts, total, primitive_names,
                  selected, centers, cluster_info, cfg, seed, device):
    rng = np.random.default_rng(seed + 811)
    torch.manual_seed(seed + 811)
    quotas = exact_quotas(counts, total)
    frames, quota_rows = [], []
    for cluster, quota in enumerate(quotas):
        if quota == 0:
            continue
        available = np.flatnonzero(labels[eligible_ids] == cluster)
        if not len(available):
            raise RuntimeError(f"Cluster {cluster} has no continuous historical window.")
        accepted, attempted = 0, 0
        for _ in range(cfg["generation_max_rounds"]):
            remaining = quota - accepted
            if remaining <= 0:
                break
            size = min(1024, max(128, remaining*3))
            indices = rng.choice(available, size=size, replace=True)
            c = torch.as_tensor(context[indices], dtype=torch.float32, device=device)
            with torch.no_grad():
                regime = torch.full((size,), cluster, dtype=torch.long, device=device)
                full, raw = mapping(g(c, torch.randn(size, cfg["noise_dim"], device=device), regime))
            frame = pd.DataFrame(raw.cpu().numpy(), columns=primitive_names + ["DI", "RI_proxy"])
            inferred = classify_generated(frame, selected, centers, cluster_info)
            good = np.flatnonzero(generation_acceptance_mask(frame, inferred, cluster,
                cfg.get("generation_peak_max")))[:remaining]
            frame = frame.iloc[good].copy()
            frame["context_id"] = eligible_ids[indices[good]]
            frame["requested_cluster"] = cluster
            frame["assigned_cluster"] = inferred[good]
            frames.append(frame)
            accepted += len(frame)
            attempted += size
        quota_rows.append({"cluster": cluster, "requested": int(quota), "accepted": int(accepted), "attempted": attempted})
        # Failure stays explicit: do not silently substitute duplicated real rows.
        if accepted < quota:
            print(f"WARNING cluster={cluster}: generation quota {accepted}/{quota} after {attempted} attempts", flush=True)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=primitive_names+["DI", "RI_proxy", "context_id"])
    return result, pd.DataFrame(quota_rows)


def model_factory(name, seed, cfg):
    if name == "rf":
        return RandomForestRegressor(n_estimators=cfg["rf_trees"], min_samples_leaf=3, max_features=0.8, random_state=seed, n_jobs=4)
    if name == "hgb":
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, early_stopping=False, random_state=seed)
    if name == "svr":
        return make_pipeline(StandardScaler(), SVR(C=50.0, epsilon=2.0, gamma="scale"))
    raise ValueError(name)


def metrics(y, prediction):
    mask = y > 75
    observed, predicted = mask, prediction > 75
    tp = int((observed & predicted).sum())
    fp = int((~observed & predicted).sum())
    fn = int((observed & ~predicted).sum())
    return {"n": len(y), "n_pollution": int(mask.sum()), "rmse_all": float(np.sqrt(mean_squared_error(y, prediction))),
        "rmse_pollution": float(np.sqrt(mean_squared_error(y[mask], prediction[mask]))) if mask.any() else None,
        "mae": float(mean_absolute_error(y, prediction)), "r2": float(r2_score(y, prediction)),
        "bias_pollution": float((prediction[mask]-y[mask]).mean()) if mask.any() else None,
        "pollution_precision": tp/(tp+fp) if tp+fp else 0.0, "pollution_recall": tp/(tp+fn) if tp+fn else 0.0,
        "pollution_f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0}


def task_features(data, selected, ids, length, task, generated=None):
    """next_day uses days < endpoint exclusively; same_day is contemporaneous regression."""
    if task == "same_day":
        values = data.iloc[ids][selected].to_numpy(float) if generated is None else generated[selected].to_numpy(float)
        return values
    if task != "next_day":
        raise ValueError(task)
    lag_names = ["PM25"] + selected
    past = np.stack([data.iloc[t-length:t][lag_names].to_numpy(float) for t in ids])
    calendar = data.iloc[ids].date.dt.dayofyear.to_numpy()
    # Target-day calendar is known in advance, target-day meteorology is excluded.
    return np.column_stack([past[:, -1], past.mean(1), past.std(1),
        np.sin(2*np.pi*calendar/365.25), np.cos(2*np.pi*calendar/365.25)])


def quality(frame, real, peak):
    if not len(frame):
        return {"n_generated": 0}
    corr_di = frame.PM25.corr(frame.DI)
    corr_ri = frame.PM25.corr(frame.RI_proxy)
    return {"n_generated": len(frame), "corr_pm_di": float(corr_di) if np.isfinite(corr_di) else None,
        "corr_pm_ri_proxy": float(corr_ri) if np.isfinite(corr_ri) else None,
        "peak_exceedance_rate": float((frame.PM25>peak).mean()),
        "generated_peak": float(frame.PM25.max()), "generated_pm_std": float(frame.PM25.std()),
        "pm_std_ratio": float(frame.PM25.std()/real.PM25.std()),
        "pm_wasserstein_ug_m3": float(wasserstein_distance(frame.PM25, real.PM25)),
        "identity_DI_max_abs_error": float(np.max(np.abs(frame.DI-frame.BLH*np.hypot(frame.U10, frame.V10)))),
        "identity_RI_max_abs_error": float(np.max(np.abs(frame.RI_proxy-frame.NO2-frame.MDA8))),
        "class_mismatch_rate": float((frame.requested_cluster!=frame.assigned_cluster).mean())}


def choose_candidate(rows, baseline_rmse, cfg):
    limit = baseline_rmse * (1+cfg["max_overall_validation_degradation"])
    eligible = [r for r in rows if r["rmse_all"] <= limit]
    if not eligible:
        raise RuntimeError("No candidate satisfies validation guard; zero augmentation must be included.")
    return min(eligible, key=lambda r: (r["rmse_pollution"] if r["rmse_pollution"] is not None else r["rmse_all"], r["rmse_all"], r["ratio"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT/"configs"/"pilot.json")
    p.add_argument("--data", type=Path, default=ROOT/"data"/"supplied_data.csv")
    p.add_argument("--output", type=Path, default=ROOT/"outputs"/"pilot")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/"run_complete.json").exists():
        raise FileExistsError(f"Completed output exists at {out}. Use a new output directory.")
    torch.set_num_threads(cfg["torch_threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.time()
    data = engineer(pd.read_csv(args.data, parse_dates=["date"]))
    if data.drop(columns="date").isna().any().any():
        raise ValueError("Prepared input contains missing values; no silent full-series imputation.")
    train_mask = data.date <= pd.Timestamp(cfg["train_end"])
    val_mask = (data.date > pd.Timestamp(cfg["train_end"])) & (data.date <= pd.Timestamp(cfg["validation_end"]))
    test_mask = data.date > pd.Timestamp(cfg["validation_end"])
    train = data.loc[train_mask].copy()
    selected, selection_info = fit_feature_selection(train, cfg)
    required = {"NO2", "MDA8", "BLH", "U10", "V10"}
    primitives = ["PM25"] + [c for c in data.columns if c in (required | set(selected)) and c not in {"DI", "RI_proxy", "WS", "PM25"}]
    full_names = primitives + ["DI", "RI_proxy"]
    raw_full = data[full_names].to_numpy(float)
    full_min, full_span = raw_full[train_mask].min(0), np.maximum(np.ptp(raw_full[train_mask], axis=0), 1e-8)
    normalized = ((raw_full - full_min)/full_span).astype(np.float32)
    context, real, ids = construct_windows(normalized[:, :len(primitives)], cfg["window"])
    real = normalized[ids]
    mask_train = train_mask.to_numpy()[ids]
    ids_train, ids_val, ids_test = ids[mask_train], ids[val_mask.to_numpy()[ids]], ids[test_mask.to_numpy()[ids]]
    mapping = PhysicalMap(primitives, full_min[:len(primitives)], full_span[:len(primitives)], full_min, full_span).to(device)
    print(f"Device={device}; train={len(ids_train)} validation={len(ids_val)} test={len(ids_test)}; selected={selected}", flush=True)
    print("Fitting AP on training dates only...", flush=True)
    labels, counts, centers, cluster_info = cluster_training(train, selected, cfg)
    cfg["n_classes"] = len(counts)
    print(f"AP clusters={len(counts)} B={cluster_info['B']:.4f} triggered={cluster_info['expansion_triggered']}", flush=True)
    dump_json(out/"config_used.json", cfg)
    dump_json(out/"preprocessing.json", {**selection_info, "primitive_names": primitives, "full_names": full_names,
        "full_minimum": full_min.tolist(), "full_span": full_span.tolist(), "excluded": ["Date", "anomaly_score"],
        "window": cfg["window"], "split_sizes_raw": {"train":int(train_mask.sum()), "validation":int(val_mask.sum()), "test":int(test_mask.sum())},
        "split_sizes_windows": {"train":len(ids_train), "validation":len(ids_val), "test":len(ids_test)},
        "train_peak_ug_m3": float(train.PM25.max()), "mda8_is_proxy": True})
    dump_json(out/"clustering.json", cluster_info)
    centers.to_csv(out/"cluster_centers.csv", index=False)
    cluster_frame = train[["date", "PM25", "DI", "RI_proxy"]].copy()
    cluster_frame["cluster"] = labels
    cluster_frame.to_csv(out/"training_clusters.csv", index=False)
    data.to_csv(out/"processed_data.csv", index=False)
    pd.DataFrame({"date": data.date, "split": np.where(train_mask, "train", np.where(val_mask, "validation", "test"))}).to_csv(out/"temporal_split.csv", index=False)
    dump_json(out/"environment.json", {"python":os.sys.version, "torch":torch.__version__, "sklearn":sklearn.__version__,
        "numpy":np.__version__, "pandas":pd.__version__, "device":str(device),
        "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
        "csv_sha256":hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "code_sha256":{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/"physics.py"]}})
    validations, tests, qualities, selected_rows = [], [], [], []
    for task in cfg["tasks"]:
        prediction = data.PM25.to_numpy()[ids_test-1]
        tests.append({"seed":-1, "variant":"persistence", "task":task, "model":"persistence", "ratio":0.0, **metrics(data.PM25.to_numpy()[ids_test],prediction)})
    for seed in cfg["seeds"]:
        baselines = {}
        for task in cfg["tasks"]:
            xtrain = task_features(data, selected, ids_train, cfg["window"], task)
            xval = task_features(data, selected, ids_val, cfg["window"], task)
            xtest = task_features(data, selected, ids_test, cfg["window"], task)
            ytrain, yval, ytest = [data.PM25.to_numpy()[j] for j in (ids_train, ids_val, ids_test)]
            for model_name in cfg["models"]:
                model = model_factory(model_name, seed, cfg).fit(xtrain, ytrain)
                base = {"seed":seed,"variant":"no_augmentation","task":task,"model":model_name,"ratio":0.0, **metrics(yval,model.predict(xval))}
                baselines[task,model_name] = base
                validations.append(base)
                baseline_prediction = model.predict(xtest)
                tests.append({**base, **metrics(ytest,baseline_prediction)})
                baseline_dir = out/f"seed_{seed}"/"no_augmentation"
                baseline_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"date":data.iloc[ids_test].date.to_numpy(),"observed_pm25":ytest,
                    "predicted_pm25":baseline_prediction}).to_csv(baseline_dir/f"predictions_{task}_{model_name}.csv",index=False)
        for variant in cfg["variants"]:
            vout = out/f"seed_{seed}"/variant
            vout.mkdir(parents=True, exist_ok=True)
            needs_generator = cluster_info["expansion_triggered"] or cfg.get("force_augmentation_for_ablation", False)
            generator = None if variant=="bootstrap" or not needs_generator else train_gan(context[mask_train], real[mask_train], mapping, cfg, variant, seed, vout, device,labels[ids_train])
            candidates = {(task, name):[{**baselines[task,name],"variant":variant,"n_generated":0}] for task in cfg["tasks"] for name in cfg["models"]}
            candidate_models = {}
            for ratio in cfg["augmentation_ratios"]:
                if ratio==0:
                    continue
                if not cluster_info["expansion_triggered"] and not cfg.get("force_augmentation_for_ablation", False):
                    print("Not augmenting: patent B trigger not reached", flush=True)
                    break
                total = round(len(ids_train)*ratio)
                if variant=="bootstrap":
                    rng = np.random.default_rng(seed+811)
                    quotas = exact_quotas(counts,total)
                    chosen = np.concatenate([rng.choice(ids_train[labels[ids_train]==c],size=q,replace=True) for c,q in enumerate(quotas)])
                    generated = data.iloc[chosen][full_names].copy().reset_index(drop=True)
                    generated["context_id"] = chosen
                    generated["requested_cluster"] = labels[chosen]
                    generated["assigned_cluster"] = labels[chosen]
                    quota_frame = pd.DataFrame({"cluster":np.arange(len(counts)),"requested":quotas,"accepted":quotas,"attempted":quotas})
                else:
                    generated, quota_frame = generate_pool(generator,mapping,context[mask_train],ids_train,labels,counts,total,primitives,
                        selected,centers,cluster_info,cfg,seed,device)
                generated.to_csv(vout/f"synthetic_ratio_{ratio:g}.csv", index=False)
                quota_frame.to_csv(vout/f"quotas_ratio_{ratio:g}.csv", index=False)
                qualities.append({"seed":seed,"variant":variant,"ratio":ratio,"requested_total":total,"quota_completion":len(generated)/total,
                    **quality(generated,train,train.PM25.max())})
                if len(generated)!=total:
                    print(f"Skipping ratio {ratio}: class quotas not achieved; explicit failure saved.", flush=True)
                    continue
                for task in cfg["tasks"]:
                    xtrain = task_features(data,selected,ids_train,cfg["window"],task)
                    xsyn = task_features(data,selected,generated.context_id.to_numpy(int),cfg["window"],task,generated)
                    combined_x = np.concatenate([xtrain,xsyn])
                    combined_y = np.concatenate([data.PM25.to_numpy()[ids_train],generated.PM25.to_numpy()])
                    xval = task_features(data,selected,ids_val,cfg["window"],task)
                    for name in cfg["models"]:
                        model = model_factory(name,seed,cfg).fit(combined_x,combined_y)
                        row = {"seed":seed,"variant":variant,"task":task,"model":name,"ratio":ratio,"n_generated":len(generated), **metrics(data.PM25.to_numpy()[ids_val],model.predict(xval))}
                        candidates[task,name].append(row)
                        validations.append(row)
                        candidate_models[task,name,ratio] = model
            # Freeze validation choices before evaluating any candidate on test.
            frozen = []
            for (task,name), rows in candidates.items():
                best = choose_candidate(rows,baselines[task,name]["rmse_all"],cfg)
                frozen.append(best)
                selected_rows.append(best)
            dump_json(vout/"validation_choices_frozen.json", frozen)
            for best in frozen:
                task,name,ratio = best["task"],best["model"],best["ratio"]
                if ratio==0:
                    model = model_factory(name,seed,cfg).fit(task_features(data,selected,ids_train,cfg["window"],task),data.PM25.to_numpy()[ids_train])
                else:
                    model = candidate_models[task,name,ratio]
                xtest = task_features(data,selected,ids_test,cfg["window"],task)
                prediction = model.predict(xtest)
                tests.append({**best, **metrics(data.PM25.to_numpy()[ids_test],prediction)})
                pd.DataFrame({"date":data.iloc[ids_test].date.to_numpy(),"observed_pm25":data.PM25.to_numpy()[ids_test],"predicted_pm25":prediction}).to_csv(vout/f"predictions_{task}_{name}.csv",index=False)
            pd.DataFrame(validations).to_csv(out/"validation_grid.csv",index=False)
            pd.DataFrame(tests).to_csv(out/"test_metrics.csv",index=False)
            pd.DataFrame(qualities).to_csv(out/"synthetic_quality.csv",index=False)
            pd.DataFrame(selected_rows).to_csv(out/"selected_by_validation.csv",index=False)
            print(f"Finished {variant} seed={seed}; elapsed={time.time()-start:.1f}s", flush=True)
    dump_json(out/"run_complete.json", {"elapsed_seconds":time.time()-start, "profile":cfg["profile"], "seeds":cfg["seeds"],
        "test_used_for_selection":False,"force_augmentation_for_ablation":cfg.get("force_augmentation_for_ablation",False),
        "patent_expansion_triggered":cluster_info["expansion_triggered"],
        "upstream_imputation_scope":"unknown; supplied final dataset accepted as-is",
        "chemistry":"RI_proxy NO2+MDA8; file units inferred, not file-documented",
        "covariance_constraints":"soft batch distribution constraints, not pointwise causal guarantees"})
    print(f"Experiment complete: {out}",flush=True)


if __name__=="__main__":
    main()
