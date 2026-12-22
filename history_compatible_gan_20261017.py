"""History-compatible GAN v2; own training bundle only, no file data readers.

Fixed two-by-two intervention: non-PM residual anchor and adversarial-only
pointwise historical-envelope loss. The envelope is the unchanged previous
pilot's empirical min/max acceptance range, not a physical law. Distinct from
conditional_temporal_losses.py's group/cross-covariance moment matching.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time

import run_experiment as ex  # sklearn/OpenMP before torch on this workstation.
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import seasonal_conditional_gan_20261017 as old

DEFAULT_CONFIG = {**old.DEFAULT_CONFIG, "history_gradient_ratio": 0.1,
                  "history_gradient_floor": 1e-12, "history_std_floor": 1e-5}
SeasonalCritic = old.SeasonalCritic
SmoothPhysicalMap = old.SmoothPhysicalMap
physical_losses = old.physical_losses
make_plan = old.make_plan
sha256 = old.sha256
_state = old._state
_forward = old._forward
_json = old._json


def content_sha256(value):
    """Stable tensor-content hash independent of torch.save archive metadata."""
    h = hashlib.sha256()
    def put(x):
        if isinstance(x, torch.Tensor):
            a = x.detach().cpu().contiguous().numpy()
            h.update(b"tensor" + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
        elif isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            h.update(b"ndarray" + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
        elif isinstance(x, dict):
            h.update(b"dict")
            for k in sorted(x, key=lambda v: (type(v).__name__, str(v))):
                put(k); put(x[k])
        elif isinstance(x, (list, tuple)):
            h.update(type(x).__name__.encode())
            for item in x:
                put(item)
        else:
            h.update((type(x).__name__ + ":" + repr(x)).encode())
    put(value)
    return h.hexdigest()


def _grad_state(module):
    return {k: None if p.grad is None else p.grad.detach().clone()
            for k, p in module.named_parameters()}


class HistoryCompatibleGenerator(old.SeasonalGenerator):
    """Same parameters/buffers as old generator; only residual base changes."""
    def __init__(self, n_classes, class_means, context_anchor, config):
        super().__init__(n_classes, class_means, True, config)
        self.context_anchor = bool(context_anchor)

    def forward(self, context, noise, labels, seasons):
        _, (hidden, _) = self.lstm(context)
        z = torch.cat([hidden[-1], noise, self.embedding(labels), seasons], dim=1)
        base = self.class_means[labels]
        if self.context_anchor:
            base = torch.cat([base[:, :1], context[:, -1, 1:]], dim=1)
        return base + self.output(z)


class HistoryEnvelope(nn.Module):
    """Dimensionless squared violations of exactly frozen hard-check bounds.

    PM uses log1p day differences, the other twenty fields raw differences.
    Scale is the own-eligible-real-row population standard deviation, floor
    1e-5. All twenty-one components and rows have equal weight. Passing this
    empirical envelope does not establish physical validity.
    """
    def __init__(self, bundle, std_floor=1e-5):
        super().__init__()
        current = np.asarray(bundle["train_full"], dtype=np.float64)
        previous = np.asarray(bundle["previous_full"], dtype=np.float64)
        if current.ndim != 2 or current.shape[1] != 21 or previous.shape != current.shape:
            raise ValueError("Aligned eligible raw train_full/previous_full[N,21] required.")
        if not np.isfinite(current).all() or not np.isfinite(previous).all():
            raise ValueError("Nonfinite history reference.")
        if (current[:, 0] < 0).any() or (previous[:, 0] < 0).any():
            raise ValueError("Nonnegative real PM required for log1p differences.")
        delta = current - previous
        delta[:, 0] = np.log1p(current[:, 0]) - np.log1p(previous[:, 0])
        tol = np.asarray(bundle["tolerance"], dtype=np.float64)
        lower = np.asarray(bundle["bounds_lo"], dtype=np.float64) - tol
        upper = np.asarray(bundle["bounds_hi"], dtype=np.float64) + tol
        scale = np.maximum(delta.std(0, ddof=0), float(std_floor))
        if lower.shape != (21,) or upper.shape != (21,) or scale.shape != (21,):
            raise ValueError("21 historical bounds/scales required.")
        if not np.isfinite(lower).all() or not np.isfinite(upper).all() or (upper < lower).any():
            raise ValueError("Invalid historical acceptance bounds.")
        for name, array in [("lower", lower), ("upper", upper), ("scale", scale)]:
            # Float64 preserves the original hard-envelope numeric definition.
            self.register_buffer(name, torch.as_tensor(array, dtype=torch.float64))
        self.n_real = len(current)
        self.std_floor = float(std_floor)

    def components(self, fake_raw, previous_raw):
        if fake_raw.shape != previous_raw.shape or fake_raw.ndim != 2 or fake_raw.shape[1] != 21:
            raise ValueError("Aligned generated and previous raw arrays[N,21] required.")
        fake, prev = fake_raw.to(torch.float64), previous_raw.to(torch.float64)
        if (fake[:, 0] < 0).any() or (prev[:, 0] < 0).any():
            raise ValueError("Nonnegative PM required; no hidden clipping in history loss.")
        delta = torch.cat([(torch.log1p(fake[:, :1]) - torch.log1p(prev[:, :1])),
                           fake[:, 1:] - prev[:, 1:]], dim=1)
        low = F.relu(self.lower - delta) / self.scale
        high = F.relu(delta - self.upper) / self.scale
        per_component = low.square() + high.square()
        return {"delta": delta, "lower_violation": low, "upper_violation": high,
                "per_component": per_component, "loss": per_component.mean()}

    def forward(self, fake_raw, previous_raw):
        return self.components(fake_raw, previous_raw)["loss"]


def generator_objective(fake, actual, critic, context, labels, seasons,
                        weights, train_std, peak_scaled, cfg, warmup=False):
    """Original season=True,physics=True target, available for independent replay."""
    rec = (F.smooth_l1_loss(fake, actual, reduction="none") * weights).sum(1).mean()
    moments = ((fake.mean(0) - actual.mean(0)).square() * weights).sum()
    moments = moments + ((fake.std(0, unbiased=False) - actual.std(0, unbiased=False)).square() * weights).sum()
    penalties = physical_losses(fake, train_std, peak_scaled, cfg["covariance_tolerance"])
    adv = -critic(context, fake, labels, seasons).mean() if not warmup else fake.new_zeros(())
    physics = cfg["physics_weight"] * (penalties["diffusion"] + penalties["chemistry"])
    total = rec if warmup else (adv + cfg["reconstruction_weight"] * rec
        + cfg["moment_weight"] * moments + cfg["peak_weight"] * penalties["peak"] + physics)
    return {"base": total, "reconstruction": rec, "moments": moments,
            "adversarial": adv, "physics": physics, "penalties": penalties}


def calibrate_history_weight(g, d, mapping, optg, optd, context, real, labels,
                             seasons, previous, envelope, weights, train_std,
                             peak_scaled, plan, cfg, out):
    """Training-only calibration, no updates and no persistent state/RNG changes."""
    epoch = int(cfg["warmup_epochs"])
    if epoch >= len(plan["epoch_permutations"]):
        raise ValueError("History calibration needs at least one adversarial epoch.")
    def snapshot():
        return {"generator": _state(g), "critic": _state(d),
                "generator_optimizer": copy.deepcopy(optg.state_dict()),
                "critic_optimizer": copy.deepcopy(optd.state_dict()),
                "generator_gradients": _grad_state(g), "critic_gradients": _grad_state(d),
                "torch_rng": torch.get_rng_state().clone(),
                "numpy_rng": copy.deepcopy(np.random.get_state()),
                "python_rng": copy.deepcopy(random.getstate()),
                "generator_training": g.training, "critic_training": d.training,
                "generator_requires_grad": [p.requires_grad for p in g.parameters()],
                "critic_requires_grad": [p.requires_grad for p in d.parameters()]}
    before = snapshot()
    before_hashes = {k: content_sha256(v) for k, v in before.items()}
    torch.save(before, Path(out) / "history_calibration_state.pt")
    records = []
    params = tuple(g.parameters())
    # The initial critic is frozen across this diagnostic replay; calibration
    # occurs after warmup but before the first adversarial critic update.
    with torch.random.fork_rng(devices=[]):
        order = plan["epoch_permutations"][epoch]
        for ib, begin in enumerate(range(0, len(context), int(cfg["batch_size"]))):
            ids = torch.as_tensor(order[begin:begin + int(cfg["batch_size"])], dtype=torch.long)
            c, actual, regime, season = context[ids], real[ids], labels[ids], seasons[ids]
            ns, ds = plan["noise_dropout_seeds"][epoch, ib, cfg["critic_steps"]]
            primitive, _ = _forward(g, c, regime, season, ns, ds, cfg["noise_dim"])
            fake, raw = mapping(primitive)
            base = generator_objective(fake, actual, d, c, regime, season,
                                       weights, train_std, peak_scaled, cfg)["base"]
            hist = envelope(raw, previous[ids])
            bg = torch.autograd.grad(base, params, retain_graph=True)
            hg = torch.autograd.grad(hist, params)
            bn = math.sqrt(sum(float(a.double().square().sum()) for a in bg))
            hn = math.sqrt(sum(float(a.double().square().sum()) for a in hg))
            records.append(dict(batch=ib, n_rows=len(ids), base_loss=float(base.detach()),
                                history_loss=float(hist.detach()), base_gradient_l2=bn,
                                history_gradient_l2=hn, noise_seed=int(ns), dropout_seed=int(ds)))
    after = snapshot()
    after_hashes = {k: content_sha256(v) for k, v in after.items()}
    if before_hashes != after_hashes:
        raise AssertionError("Calibration changed parameters, optimizers, gradients or RNG state.")
    frame = pd.DataFrame(records)
    frame.to_csv(Path(out) / "history_calibration_batches.csv", index=False)
    gb = float(np.sqrt(np.mean(frame.base_gradient_l2.to_numpy() ** 2)))
    gh = float(np.sqrt(np.mean(frame.history_gradient_l2.to_numpy() ** 2)))
    if not np.isfinite(gb) or not np.isfinite(gh) or gh <= cfg["history_gradient_floor"] or gb <= 0:
        _json(Path(out) / "history_calibration.json", {"enabled": True, "passed": False,
              "reason": "Nonfinite/zero base gradient or history gradient <= fixed floor",
              "base_gradient_rms": gb if np.isfinite(gb) else None,
              "history_gradient_rms": gh if np.isfinite(gh) else None,
              "before_sha256": before_hashes, "after_sha256": after_hashes})
        raise FloatingPointError("History gradient calibration failed; no fallback coefficient.")
    weight = float(cfg["history_gradient_ratio"]) * gb / gh
    audit = dict(enabled=True, passed=True, weight=weight,
                 target_ratio=float(cfg["history_gradient_ratio"]),
                 achieved_initial_ratio=weight * gh / gb,
                 base_gradient_rms=gb, history_gradient_rms=gh,
                 parameter_scope="all generator parameters before clipping",
                 gradient_rms_definition="sqrt(unweighted mean over minibatches of squared parameter L2 norm)",
                 reference_epoch=epoch+1, n_batches=len(frame), n_rows=int(frame.n_rows.sum()),
                 forwards=len(frame), autograd_grad_calls=2*len(frame), optimizer_updates=0,
                 base_model_state="post-warmup G and pre-first-adversarial-update D, fixed across calibration",
                 only_initial_ratio=True, weight_frozen_after_calibration=True,
                 before_sha256=before_hashes, after_sha256=after_hashes)
    _json(Path(out) / "history_calibration.json", audit)
    return weight, audit


def train_generator(bundle, context_anchor: bool, history_on: bool, seed: int, out, config=None):
    """Fit one final-checkpoint GAN to supplied own-prefix arrays only.

    Season and physics are always enabled; warmup excludes the new history term.
    Additional bundle keys: train_full,previous_full,bounds_lo,bounds_hi,tolerance.
    These are the unchanged previous pilot own-prefix envelope references.

    Required bundle keys: context[N,7,18], real[N,21], labels[N],
    seasons[N,2] onehot, minimum[21],span[21],maximum(PM raw),
    class_means[K,18],primitive_names,full_names,metadata.
    No validation rows, validation metrics, label quotas or source path needed.
    """
    season_on = physics_on = True
    start = time.perf_counter()
    cfg = dict(DEFAULT_CONFIG)
    if config:
        unknown = set(config) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown generator config keys: {sorted(unknown)}")
        cfg.update(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Generator output must be empty: {out}")
    torch.set_num_threads(int(cfg["torch_threads"]))
    torch.use_deterministic_algorithms(True)
    ex.seed_everything(int(seed))
    context = torch.as_tensor(np.asarray(bundle["context"]), dtype=torch.float32)
    real = torch.as_tensor(np.asarray(bundle["real"]), dtype=torch.float32)
    labels = torch.as_tensor(np.asarray(bundle["labels"]), dtype=torch.long)
    seasons = torch.as_tensor(np.asarray(bundle["seasons"]), dtype=torch.float32)
    means = np.asarray(bundle["class_means"], dtype=np.float32)
    n = len(context)
    if context.shape != (n, 7, 18) or real.shape != (n, 21) or seasons.shape != (n, 2):
        raise ValueError("Invalid own-prefix training shapes.")
    if labels.shape != (n,) or set(labels.tolist()) != set(range(len(means))):
        raise ValueError("AP labels must be contiguous and represented in own-prefix real rows.")
    if not all(torch.isfinite(a).all() for a in (context, real, seasons)):
        raise ValueError("Nonfinite own-prefix tensors.")
    if not torch.all((seasons == 0) | (seasons == 1)) or not torch.all(seasons.sum(1) == 1):
        raise ValueError("seasons require two exclusive one-hot columns even for off arms.")
    if bundle["primitive_names"][0] != "PM25":
        raise ValueError("PM25 must be first primitive.")
    g = HistoryCompatibleGenerator(len(means), means, context_anchor, cfg)
    d = SeasonalCritic(len(means), season_on, cfg)
    mapping = SmoothPhysicalMap(bundle["primitive_names"], bundle["full_names"],
                                bundle["minimum"], bundle["span"], cfg["positive_beta"])
    previous = torch.as_tensor(np.asarray(bundle["previous_full"]), dtype=torch.float64)
    if previous.shape != (n, 21):
        raise ValueError("Aligned own-prefix previous_full[N,21] required.")
    envelope = HistoryEnvelope(bundle, cfg["history_std_floor"])
    history_weight = 0.0
    calibration = dict(enabled=False, passed=True, weight=0.0, forwards=0, autograd_grad_calls=0, optimizer_updates=0)
    if not history_on:
        _json(out / "history_calibration.json", calibration)
    optg = torch.optim.Adam(g.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["adam_betas"]))
    optd = torch.optim.Adam(d.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["adam_betas"]))
    torch.save({"generator": _state(g), "critic": _state(d),
                "generator_optimizer": optg.state_dict(), "critic_optimizer": optd.state_dict(),
                "seed": int(seed), "season_on": bool(season_on), "physics_on": bool(physics_on),
                "context_anchor": bool(context_anchor), "history_on": bool(history_on)},
               out / "initial_state.pt")
    plan = make_plan(n, seed, cfg)
    np.savez_compressed(out / "shared_plan.npz", **plan)
    train_std = real.std(0, unbiased=False).clamp_min(1e-5)
    peak_scaled = (float(bundle["maximum"]) - float(mapping.full_minimum[0])) / float(mapping.full_span[0])
    weights = torch.full((21,), 0.5 / 20, dtype=torch.float32)
    weights[0] = 0.5
    _json(out / "training_reference.json", {
        "config": cfg, "seed": int(seed), "season_on": bool(season_on), "physics_on": bool(physics_on),
                "context_anchor": bool(context_anchor), "history_on": bool(history_on),
        "n": n, "n_classes": len(means), "primitive_names": list(bundle["primitive_names"]),
        "full_names": list(bundle["full_names"]), "minimum": np.asarray(bundle["minimum"]).tolist(),
        "span": np.asarray(bundle["span"]).tolist(), "peak_raw": float(bundle["maximum"]),
        "peak_scaled": peak_scaled, "train_std_population_clamped": train_std.tolist(),
        "target_weights": weights.tolist(), "metadata": bundle.get("metadata", {}),
        "natural_empirical_training": True, "quota_reweighted_training": False,
        "critic_output": "21 outputs weighted PM=.5, eachother=.5/20, summed WGAN score", "positive_map": "span*softplus(raw/span,beta=20); no PM upper cap",
        "moment_reference": "same natural minibatch of own-prefix actual rows", "checkpoint_rule": "last epoch only",
        "rng_plan": "numpy.default_rng(seed+901017); saved permutations and noise/dropout/interpolation seeds",
        "residual_anchor": "classmean PM + last-context non-PM" if context_anchor else "class means all primitive fields",
        "history_loss_definition": "mean of standardized squared envelope hinges over rows and all21fields; PM log1p difference, other20raw; adversarial only",
        "history_lower": envelope.lower.tolist(), "history_upper": envelope.upper.tolist(),
        "history_scale_population_std": envelope.scale.tolist(),
        "history_calibration_rule": "once after warmup before first adversarial critic update; first adversarial epoch batches; all G parameter gradient RMS ratio=.1; no state/RNG change; fixed thereafter",
    })
    histories, g_updates, d_updates = [], 0, 0
    first_adversarial_saved = False
    peak_positive_adversarial_batches = 0
    g.train(); d.train()
    for epoch, order in enumerate(plan["epoch_permutations"]):
        warmup = epoch < cfg["warmup_epochs"]
        if history_on and epoch == cfg["warmup_epochs"]:
            history_weight, calibration = calibrate_history_weight(
                g, d, mapping, optg, optd, context, real, labels, seasons, previous,
                envelope, weights, train_std, peak_scaled, plan, cfg, out)
        records = []
        for ib, begin in enumerate(range(0, n, cfg["batch_size"])):
            ids_np = order[begin:begin + cfg["batch_size"]]
            ids = torch.as_tensor(ids_np, dtype=torch.long)
            c, actual, regime, season = context[ids], real[ids], labels[ids], seasons[ids]
            last_d = last_gp = real.new_zeros(())
            if not warmup:
                for step in range(cfg["critic_steps"]):
                    ns, ds = plan["noise_dropout_seeds"][epoch, ib, step]
                    with torch.no_grad():
                        primitive, _ = _forward(g, c, regime, season, ns, ds, cfg["noise_dim"])
                        fake_d, _ = mapping(primitive)
                    arng = torch.Generator(device="cpu").manual_seed(int(plan["interpolation_seeds"][epoch, ib, step]))
                    alpha = torch.rand((len(c), 1), generator=arng)
                    interpolated = (alpha * actual + (1 - alpha) * fake_d).requires_grad_(True)
                    gradients = torch.autograd.grad(d(c, interpolated, regime, season).sum(),
                                                    interpolated, create_graph=True)[0]
                    gp = (gradients.norm(2, dim=1) - 1).square().mean()
                    ld = d(c, fake_d, regime, season).mean() - d(c, actual, regime, season).mean() + cfg["gradient_penalty"] * gp
                    optd.zero_grad(set_to_none=True)
                    ld.backward()
                    if not torch.isfinite(ld):
                        raise FloatingPointError("Nonfinite critic loss; no fallback checkpoint.")
                    optd.step(); d_updates += 1
                    last_d, last_gp = ld.detach(), gp.detach()
            for p in d.parameters():
                p.requires_grad_(False)
            ns, ds = plan["noise_dropout_seeds"][epoch, ib, cfg["critic_steps"]]
            witness_now = g_updates == 0 or (not warmup and not first_adversarial_saved)
            before = _state(g) if witness_now else None
            optimizer_before = copy.deepcopy(optg.state_dict()) if witness_now else None
            primitive, noise = _forward(g, c, regime, season, ns, ds, cfg["noise_dim"])
            fake, fake_raw = mapping(primitive)
            history_penalty = envelope(fake_raw, previous[ids])
            rec = (F.smooth_l1_loss(fake, actual, reduction="none") * weights).sum(1).mean()
            moments = ((fake.mean(0) - actual.mean(0)).square() * weights).sum()
            moments = moments + ((fake.std(0, unbiased=False) - actual.std(0, unbiased=False)).square() * weights).sum()
            penalties = physical_losses(fake, train_std, peak_scaled, cfg["covariance_tolerance"])
            if not warmup and float(penalties["peak"].detach()) > 0:
                peak_positive_adversarial_batches += 1
            adv = -d(c, fake, regime, season).mean() if not warmup else fake.new_zeros(())
            physics = cfg["physics_weight"] * (penalties["diffusion"] + penalties["chemistry"]) if physics_on else fake.new_zeros(())
            if warmup:
                loss = rec
            else:
                loss = adv + cfg["reconstruction_weight"] * rec + cfg["moment_weight"] * moments + cfg["peak_weight"] * penalties["peak"] + physics
            base_loss = loss
            if not warmup and history_on:
                loss = loss + history_weight * history_penalty
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite generator loss; no fallback checkpoint.")
            optg.zero_grad(set_to_none=True)
            loss.backward()
            gradients_before_clip = {k: p.grad.detach().clone() for k, p in g.named_parameters()} if witness_now else None
            grad_norm = nn.utils.clip_grad_norm_(g.parameters(), cfg["gradient_clip_norm"])
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Nonfinite generator gradients.")
            gradients_after_clip = {k: p.grad.detach().clone() for k, p in g.named_parameters()} if witness_now else None
            optg.step(); g_updates += 1
            if witness_now:
                dropout_rng = torch.Generator(device="cpu").manual_seed(int(ds)).get_state()
                witness = {"epoch": epoch + 1, "phase": "warmup" if warmup else "adversarial", "batch": ib, "ids": ids,
                            "noise_seed": int(ns), "dropout_seed": int(ds), "noise": noise.detach(),
                            "dropout_rng_before_forward": dropout_rng,
                            "before": before, "gradients_before_clip": gradients_before_clip,
                            "gradients_after_clip": gradients_after_clip, "gradient_norm_before_clip": float(grad_norm),
                            "after": _state(g), "optimizer_before": optimizer_before,
                            "optimizer_after": copy.deepcopy(optg.state_dict()), "critic_before_generator": _state(d),
                            "loss": float(loss.detach()), "base_loss": float(base_loss.detach()),
                            "history_penalty": float(history_penalty.detach()), "history_weight": history_weight,
                            "previous_full": previous[ids],
                            "context_anchor": bool(context_anchor), "history_on": bool(history_on),
                            "reconstruction": float(rec.detach()),
                            "adversarial": float(adv.detach()), "moments": float(moments.detach()),
                            "penalties": {k: float(v.detach()) for k,v in penalties.items()},
                            "context": c, "actual": actual, "labels": regime, "seasons": season}
                witness_name = "first_generator_update_witness.pt" if g_updates == 1 else "first_adversarial_generator_update_witness.pt"
                torch.save(witness, out / witness_name)
                if not warmup:
                    first_adversarial_saved = True
            for p in d.parameters():
                p.requires_grad_(True)
            records.append({"batch_n": len(c), "generator_total": float(loss.detach()),
                            "history_penalty": float(history_penalty.detach()), "history_weight": history_weight,
                            "base_total": float(base_loss.detach()),
                            "adversarial": float(adv.detach()), "reconstruction": float(rec.detach()),
                            "moments": float(moments.detach()), "peak": float(penalties["peak"].detach()),
                            "diffusion": float(penalties["diffusion"].detach()),
                            "chemistry": float(penalties["chemistry"].detach()),
                            "cov_di": float(penalties["cov_di"].detach()), "cov_ri": float(penalties["cov_ri"].detach()),
                            "gradient_norm_before_clip": float(grad_norm),
                            "critic_last": float(last_d), "gradient_penalty_last": float(last_gp)})
        frame = pd.DataFrame(records)
        row = {"epoch": epoch + 1, "phase": "warmup" if warmup else "adversarial",
               "n_rows": int(frame.batch_n.sum()), "n_batches": len(frame)}
        for key in frame.columns.drop("batch_n"):
            row[key] = float(np.average(frame[key], weights=frame.batch_n))
        histories.append(row)
        pd.DataFrame(histories).to_csv(out / "training_history.csv", index=False)
        if (epoch + 1) % 10 == 0 or epoch + 1 == len(plan["epoch_permutations"]):
            print(f"GAN context_anchor={int(context_anchor)} history={int(history_on)} seed={seed} epoch={epoch+1} loss={row['generator_total']:.6f} peak={row['peak']:.6g} DI={row['diffusion']:.6g} RI={row['chemistry']:.6g}", flush=True)
    g.eval(); d.eval()
    model_path = out / "model.pt"
    torch.save({"generator": _state(g), "critic": _state(d), "mapping": _state(mapping),
                "generator_optimizer": optg.state_dict(), "critic_optimizer": optd.state_dict(),
                "config": cfg, "seed": int(seed), "season_on": bool(season_on), "physics_on": bool(physics_on),
                "context_anchor": bool(context_anchor), "history_on": bool(history_on),
                "primitive_names": list(bundle["primitive_names"]), "full_names": list(bundle["full_names"]),
                "n_classes": len(means), "class_means": torch.as_tensor(means),
                "peak_scaled": peak_scaled, "train_std": train_std,
                "history_envelope": _state(envelope), "history_weight": history_weight,
                "history_calibration": calibration,
                "metadata": bundle.get("metadata", {})}, model_path)
    audit = {"completed": True, "seed": int(seed), "season_on": bool(season_on), "physics_on": bool(physics_on),
             "context_anchor": bool(context_anchor), "history_on": bool(history_on),
             "history_weight": history_weight,
             "history_calibration_forwards": calibration["forwards"],
             "history_calibration_autograd_grad_calls": calibration["autograd_grad_calls"],
             "history_calibration_optimizer_updates": 0,
             "actual_generator_fits": 1, "warmup_runs": int(cfg["warmup_epochs"] > 0),
             "n_train_rows": n, "warmup_epochs": cfg["warmup_epochs"],
             "adversarial_epochs": cfg["adversarial_epochs"], "generator_updates": g_updates,
             "critic_updates": d_updates, "validation_rows_seen": 0,
             "softpeak_positive_adversarial_batches": peak_positive_adversarial_batches,
             "source_csv_reads": 0, "generated_rows_saved": 0, "checkpoint_rule": "final epoch only",
             "seconds": time.perf_counter() - start,
             "parameter_count_generator": sum(p.numel() for p in g.parameters()),
             "parameter_count_critic": sum(p.numel() for p in d.parameters()),
             "initial_state_sha256": sha256(out / "initial_state.pt"),
             "shared_plan_sha256": sha256(out / "shared_plan.npz"),
             "model_sha256": sha256(model_path)}
    _json(out / "fit_audit.json", audit)
    return {"model_path": str(model_path.resolve()), "history_path": str((out / "training_history.csv").resolve()),
            "fit_audit_path": str((out / "fit_audit.json").resolve()), **audit}


def restore_generator(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    g = HistoryCompatibleGenerator(saved["n_classes"], saved["class_means"],
                                   saved["context_anchor"], cfg)
    mapping = SmoothPhysicalMap(saved["primitive_names"], saved["full_names"],
                                saved["mapping"]["full_minimum"], saved["mapping"]["full_span"],
                                cfg["positive_beta"])
    g.load_state_dict(saved["generator"])
    mapping.load_state_dict(saved["mapping"])
    g.eval(); mapping.eval()
    return g, mapping

