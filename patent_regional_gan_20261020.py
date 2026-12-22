# Derived mechanically from patent_lipschitz_gan_20261020.py.
# Scientific intervention: optional same-day neighbour PM in G AND D.
# Two-channel capacity, losses, optimizers, budgets and RNG plans unchanged.
# Previous seasonal conditioning is not used by this experiment.
# Standard cGAN conditioning: https://arxiv.org/abs/1411.1784
"""Frozen six-arm pilot GAN components; this module never reads source data.

The regional_state and covariance switches change only conditioning values and specified
loss terms. All arms retain equal parameter counts and common initial states,
orders, noise, interpolation and dropout seeds. The positive physical map is
shared by all arms; its softplus has no upper PM bound, so peak loss is active.
"""
from __future__ import annotations

import hashlib
import json
import math
import copy
from pathlib import Path
import time

import run_experiment as ex  # sklearn/OpenMP must initialize before torch here.
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_CONFIG = {
    "noise_dim": 8, "hidden_size": 64, "class_embedding_dim": 8,
    "critic_hidden": [64, 64, 32], "dropout": 0.1,
    "batch_size": 256, "warmup_epochs": 20, "adversarial_epochs": 80,
    "critic_steps": 3, "learning_rate": 2e-4, "adam_betas": [0.5, 0.9],
    "gradient_penalty": 10.0, "gradient_penalty_mode": "lp", "reconstruction_weight": 2.0,
    "moment_weight": 5.0, "peak_weight": 0.2, "physics_weight": 0.2,
    "covariance_tolerance": 0.01, "positive_beta": 20.0,
    "gradient_clip_norm": 10.0, "torch_threads": 1,
}


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _seeded_randn(shape, seed):
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=rng, dtype=torch.float32)


class RegionalGenerator(nn.Module):
    def __init__(self, n_classes, class_means, regional_on, config):
        super().__init__()
        self.regional_on = bool(regional_on)
        self.config = dict(config)
        self.embedding = nn.Embedding(n_classes, config["class_embedding_dim"])
        self.register_buffer("class_means", torch.as_tensor(class_means, dtype=torch.float32))
        self.lstm = nn.LSTM(18, config["hidden_size"], batch_first=True)
        n = config["hidden_size"] + config["noise_dim"] + config["class_embedding_dim"] + 2
        self.output = nn.Sequential(nn.Linear(n, config["hidden_size"]), nn.ReLU(),
                                    nn.Dropout(config["dropout"]),
                                    nn.Linear(config["hidden_size"], 18))

    def forward(self, context, noise, labels, regional):
        _, (hidden, _) = self.lstm(context)
        regional_state = regional if self.regional_on else torch.zeros_like(regional)
        z = torch.cat([hidden[-1], noise, self.embedding(labels), regional_state], dim=1)
        return self.class_means[labels] + self.output(z)


class RegionalCritic(nn.Module):
    def __init__(self, n_classes, regional_on, config):
        super().__init__()
        self.regional_on = bool(regional_on)
        self.embedding = nn.Embedding(n_classes, config["class_embedding_dim"])
        n = 7 * 18 + 21 + config["class_embedding_dim"] + 2
        blocks = []
        for h in config["critic_hidden"]:
            blocks += [nn.Linear(n, h), nn.ReLU()]
            n = h
        blocks.append(nn.Linear(n, 21))
        self.net = nn.Sequential(*blocks)
        weights = torch.full((21,), 0.5 / 20, dtype=torch.float32)
        weights[0] = 0.5
        self.register_buffer("weights", weights)

    def forward(self, context, target, labels, regional):
        regional_state = regional if self.regional_on else torch.zeros_like(regional)
        z = torch.cat([context.flatten(1), target, self.embedding(labels), regional_state], dim=1)
        return (self.net(z) * self.weights).sum(1)


class SmoothPhysicalMap(nn.Module):
    def __init__(self, primitive_names, full_names, minimum, span, positive_beta=20.0):
        super().__init__()
        self.names = list(primitive_names)
        self.full_names = list(full_names)
        self.beta = float(positive_beta)
        if len(self.names) != 18 or self.full_names != self.names + ["WS", "DI", "RI_proxy"]:
            raise ValueError("Expected18primitive columns, followed by WS,DI,RI_proxy.")
        self.register_buffer("full_minimum", torch.as_tensor(minimum, dtype=torch.float32))
        self.register_buffer("full_span", torch.as_tensor(span, dtype=torch.float32))
        if self.full_minimum.shape != (21,) or self.full_span.shape != (21,):
            raise ValueError("minimum and span must each have21entries.")
        if (self.full_span <= 0).any():
            raise ValueError("Training-only normalization spans must be positive.")
        self.pos = {name: i for i, name in enumerate(self.names)}
        for name in ["PM25", "U10", "V10", "BLH", "NO2", "MDA8"]:
            if name not in self.pos:
                raise ValueError(f"Missing physical primitive {name}")
        self.nonnegative = {"PM25", "MDA8", "NO2", "BLH", "SSR", "SLP", "TP", "T2m"}

    def forward(self, primitive_scaled):
        primitive_raw = primitive_scaled * self.full_span[:18] + self.full_minimum[:18]
        cols = []
        for i, name in enumerate(self.names):
            col = primitive_raw[:, i]
            if name in self.nonnegative:
                # Span-scaled softplus is smooth, nonnegative and uncapped.
                col = self.full_span[i] * F.softplus(col / self.full_span[i], beta=self.beta)
            if name == "RH":
                col = col.clamp(0, 100)
            if name == "TCC":
                col = col.clamp(0, 1)
            cols.append(col)
        raw = torch.stack(cols, dim=1)
        # Stabilizer only changes WS below physical float precision in normal wind.
        ws = torch.sqrt(raw[:, self.pos["U10"]].square()
                        + raw[:, self.pos["V10"]].square() + 1e-12)
        di = raw[:, self.pos["BLH"]] * ws
        ri = raw[:, self.pos["NO2"]] + raw[:, self.pos["MDA8"]]
        full_raw = torch.cat([raw, ws[:, None], di[:, None], ri[:, None]], dim=1)
        return (full_raw - self.full_minimum) / self.full_span, full_raw


def physical_losses(fake, train_std, peak_scaled, tolerance=0.01):
    """Covariances use fixed natural training population standard deviations."""
    def cov(a, b):
        return ((a - a.mean()) * (b - b.mean())).mean()
    di = cov(fake[:, 0], fake[:, 19]) / (train_std[0] * train_std[19])
    ri = cov(fake[:, 0], fake[:, 20]) / (train_std[0] * train_std[20])
    return {
        "peak": F.relu(fake[:, 0] - peak_scaled).square().mean(),
        "diffusion": F.relu(di - tolerance),
        "chemistry": F.relu(-ri - tolerance), "cov_di": di, "cov_ri": ri,
    }


def make_plan(n, seed, config):
    total = int(config["warmup_epochs"] + config["adversarial_epochs"])
    nb = math.ceil(n / config["batch_size"])
    rng = np.random.default_rng(int(seed) + 901017)
    orders = np.stack([rng.permutation(n) for _ in range(total)])
    # Last forward slot is the G update; previous slots are D fake forwards.
    draws = rng.integers(1, 2**31 - 1, size=(total, nb, config["critic_steps"] + 1, 2), dtype=np.int64)
    alphas = rng.integers(1, 2**31 - 1, size=(total, nb, config["critic_steps"]), dtype=np.int64)
    return {"epoch_permutations": orders, "noise_dropout_seeds": draws,
            "interpolation_seeds": alphas}


def _forward(g, context, labels, regional, noise_seed, dropout_seed, noise_dim):
    torch.manual_seed(int(dropout_seed))
    noise = _seeded_randn((len(context), noise_dim), noise_seed)
    return g(context, noise, labels, regional), noise


def train_generator(bundle, regional_on: bool, physics_on: bool, seed: int, out, config=None):
    """Fit one final-checkpoint GAN to supplied own-prefix arrays only.

    Required bundle keys: context[N,7,18], real[N,21], labels[N],
    regional[N,2] continuous, minimum[21],span[21],maximum(PM raw),
    class_means[K,18],primitive_names,full_names,metadata.
    No validation rows, validation metrics, label quotas or source path needed.
    """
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
    regional = torch.as_tensor(np.asarray(bundle["regional"]), dtype=torch.float32)
    means = np.asarray(bundle["class_means"], dtype=np.float32)
    n = len(context)
    if context.shape != (n, 7, 18) or real.shape != (n, 21) or regional.shape != (n, 2):
        raise ValueError("Invalid own-prefix training shapes.")
    if labels.shape != (n,) or set(labels.tolist()) != set(range(len(means))):
        raise ValueError("AP labels must be contiguous and represented in own-prefix real rows.")
    if not all(torch.isfinite(a).all() for a in (context, real, regional)):
        raise ValueError("Nonfinite own-prefix tensors.")
    # Regional channels are continuous training-scaled neighbour concentrations.
    if bundle["primitive_names"][0] != "PM25":
        raise ValueError("PM25 must be first primitive.")
    g = RegionalGenerator(len(means), means, regional_on, cfg)
    d = RegionalCritic(len(means), regional_on, cfg)
    mapping = SmoothPhysicalMap(bundle["primitive_names"], bundle["full_names"],
                                bundle["minimum"], bundle["span"], cfg["positive_beta"])
    optg = torch.optim.Adam(g.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["adam_betas"]))
    optd = torch.optim.Adam(d.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["adam_betas"]))
    torch.save({"generator": _state(g), "critic": _state(d),
                "generator_optimizer": optg.state_dict(), "critic_optimizer": optd.state_dict(),
                "seed": int(seed), "regional_on": bool(regional_on), "physics_on": bool(physics_on)},
               out / "initial_state.pt")
    plan = make_plan(n, seed, cfg)
    np.savez_compressed(out / "shared_plan.npz", **plan)
    train_std = real.std(0, unbiased=False).clamp_min(1e-5)
    peak_scaled = (float(bundle["maximum"]) - float(mapping.full_minimum[0])) / float(mapping.full_span[0])
    weights = torch.full((21,), 0.5 / 20, dtype=torch.float32)
    weights[0] = 0.5
    _json(out / "training_reference.json", {
        "config": cfg, "seed": int(seed), "regional_on": bool(regional_on), "physics_on": bool(physics_on),
        "n": n, "n_classes": len(means), "primitive_names": list(bundle["primitive_names"]),
        "full_names": list(bundle["full_names"]), "minimum": np.asarray(bundle["minimum"]).tolist(),
        "span": np.asarray(bundle["span"]).tolist(), "peak_raw": float(bundle["maximum"]),
        "peak_scaled": peak_scaled, "train_std_population_clamped": train_std.tolist(),
        "target_weights": weights.tolist(), "metadata": bundle.get("metadata", {}),
        "natural_empirical_training": True, "quota_reweighted_training": False,
        "critic_output": "21 outputs weighted PM=.5, eachother=.5/20, summed WGAN score", "positive_map": "span*softplus(raw/span,beta=20); no PM upper cap",
        "moment_reference": "same natural minibatch of own-prefix actual rows", "checkpoint_rule": "last epoch only",
        "rng_plan": "numpy.default_rng(seed+901017); saved permutations and noise/dropout/interpolation seeds",
    })
    histories, g_updates, d_updates = [], 0, 0
    first_adversarial_saved = False
    peak_positive_adversarial_batches = 0
    g.train(); d.train()
    for epoch, order in enumerate(plan["epoch_permutations"]):
        warmup = epoch < cfg["warmup_epochs"]
        records = []
        for ib, begin in enumerate(range(0, n, cfg["batch_size"])):
            ids_np = order[begin:begin + cfg["batch_size"]]
            ids = torch.as_tensor(ids_np, dtype=torch.long)
            c, actual, regime, regional_state = context[ids], real[ids], labels[ids], regional[ids]
            last_d = last_gp = real.new_zeros(())
            if not warmup:
                for step in range(cfg["critic_steps"]):
                    ns, ds = plan["noise_dropout_seeds"][epoch, ib, step]
                    with torch.no_grad():
                        primitive, _ = _forward(g, c, regime, regional_state, ns, ds, cfg["noise_dim"])
                        fake_d, _ = mapping(primitive)
                    arng = torch.Generator(device="cpu").manual_seed(int(plan["interpolation_seeds"][epoch, ib, step]))
                    alpha = torch.rand((len(c), 1), generator=arng)
                    interpolated = (alpha * actual + (1 - alpha) * fake_d).requires_grad_(True)
                    gradients = torch.autograd.grad(d(c, interpolated, regime, regional_state).sum(),
                                                    interpolated, create_graph=True)[0]
                    norm = gradients.norm(2, dim=1)
                    if cfg["gradient_penalty_mode"] not in {"lp", "gp"}:
                        raise ValueError("Unplanned critic penalty")
                    gp = (F.relu(norm - 1) if cfg["gradient_penalty_mode"] == "lp" else norm - 1).square().mean()
                    ld = d(c, fake_d, regime, regional_state).mean() - d(c, actual, regime, regional_state).mean() + cfg["gradient_penalty"] * gp
                    first_d = epoch == cfg["warmup_epochs"] and ib == 0 and step == 0
                    if first_d:
                        d_before = _state(d)
                    optd.zero_grad(set_to_none=True)
                    ld.backward()
                    if first_d:
                        torch.save(dict(before=d_before, context=c, actual=actual,
                            fake=fake_d, labels=regime, regional=regional_state, alpha=alpha,
                            loss=float(ld.detach()), penalty=float(gp.detach()),
                            norms=norm.detach(), gradients={k:p.grad.detach().clone() for k,p in d.named_parameters()},
                            mode=cfg["gradient_penalty_mode"]), out / "first_critic_update_witness.pt")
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
            primitive, noise = _forward(g, c, regime, regional_state, ns, ds, cfg["noise_dim"])
            fake, _ = mapping(primitive)
            rec = (F.smooth_l1_loss(fake, actual, reduction="none") * weights).sum(1).mean()
            moments = ((fake.mean(0) - actual.mean(0)).square() * weights).sum()
            moments = moments + ((fake.std(0, unbiased=False) - actual.std(0, unbiased=False)).square() * weights).sum()
            penalties = physical_losses(fake, train_std, peak_scaled, cfg["covariance_tolerance"])
            if not warmup and float(penalties["peak"].detach()) > 0:
                peak_positive_adversarial_batches += 1
            adv = -d(c, fake, regime, regional_state).mean() if not warmup else fake.new_zeros(())
            physics = cfg["physics_weight"] * (penalties["diffusion"] + penalties["chemistry"]) if physics_on else fake.new_zeros(())
            if warmup:
                loss = rec
            else:
                loss = adv + cfg["reconstruction_weight"] * rec + cfg["moment_weight"] * moments + cfg["peak_weight"] * penalties["peak"] + physics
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
                            "loss": float(loss.detach()), "reconstruction": float(rec.detach()),
                            "adversarial": float(adv.detach()), "moments": float(moments.detach()),
                            "penalties": {k: float(v.detach()) for k,v in penalties.items()},
                            "context": c, "actual": actual, "labels": regime, "regional": regional_state}
                witness_name = "first_generator_update_witness.pt" if g_updates == 1 else "first_adversarial_generator_update_witness.pt"
                torch.save(witness, out / witness_name)
                if not warmup:
                    first_adversarial_saved = True
            for p in d.parameters():
                p.requires_grad_(True)
            records.append({"batch_n": len(c), "generator_total": float(loss.detach()),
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
            print(f"GAN regional_state={int(regional_on)} physics={int(physics_on)} seed={seed} epoch={epoch+1} loss={row['generator_total']:.6f} peak={row['peak']:.6g} DI={row['diffusion']:.6g} RI={row['chemistry']:.6g}", flush=True)
    g.eval(); d.eval()
    model_path = out / "model.pt"
    torch.save({"generator": _state(g), "critic": _state(d), "mapping": _state(mapping),
                "generator_optimizer": optg.state_dict(), "critic_optimizer": optd.state_dict(),
                "config": cfg, "seed": int(seed), "regional_on": bool(regional_on), "physics_on": bool(physics_on),
                "primitive_names": list(bundle["primitive_names"]), "full_names": list(bundle["full_names"]),
                "n_classes": len(means), "class_means": torch.as_tensor(means),
                "peak_scaled": peak_scaled, "train_std": train_std,
                "metadata": bundle.get("metadata", {})}, model_path)
    audit = {"completed": True, "seed": int(seed), "regional_on": bool(regional_on), "physics_on": bool(physics_on),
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
    g = RegionalGenerator(saved["n_classes"], saved["class_means"], saved["regional_on"], cfg)
    mapping = SmoothPhysicalMap(saved["primitive_names"], saved["full_names"],
                                saved["mapping"]["full_minimum"], saved["mapping"]["full_span"],
                                cfg["positive_beta"])
    g.load_state_dict(saved["generator"]); mapping.load_state_dict(saved["mapping"])
    g.eval(); mapping.eval()
    return g, mapping
