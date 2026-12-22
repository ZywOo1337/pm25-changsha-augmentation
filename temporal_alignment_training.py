"""Crossed scale/group temporal alignment of the frozen epoch100 physical GAN.

This is a new fit with new Adam optimizers, not exact resumption: the parent
checkpoint contains neither optimizer nor random-generator state. Each new
variant receives the same additional adversarial epochs at lambda one. The
matched lambda-zero and log_prev arms are reused from the first round. Only the
final checkpoint is saved; original A/B probes are final training diagnostics
and do not select an epoch, a variant, or a downstream model.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import run_experiment as ex  # sklearn/OpenMP must initialize before torch.
import class_consistency_losses as class_losses
import full_environment_gan as joint
import gan_checkpoint_control as control
from conditional_temporal_losses import ConditionalTemporalTargets
import numpy as np
import pandas as pd
import torch


LOSS_COLUMNS = [
    "generator_total", "adversarial", "reconstruction", "moments", "peak",
    "diffusion", "chemistry", "critic_loss", "gradient_penalty",
    "class_consistency", "within_class_moments", "within_class_mean",
    "within_class_std", "within_represented_classes", "temporal_consistency",
    "temporal_mean", "temporal_delta_cov", "temporal_history_cov",
    "temporal_represented_groups",
]


def _state_hash(state):
    """Content hash independent of torch.save container details and device."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        values = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(str(tuple(values.shape)).encode("ascii"))
        digest.update(values.numpy().tobytes())
    return digest.hexdigest()


def _array_hash(values):
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(str(tuple(values.shape)).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def _restore_frozen(module, state, name):
    # Recalibration is checked, then the parent buffers are restored exactly.
    # A different prefix, mapping, quota, or AP calibration must fail loudly.
    if _state_hash(module.state_dict()) != _state_hash(state):
        raise ValueError(f"Reconstructed {name} buffers differ from the parent checkpoint.")
    module.load_state_dict(state, strict=True)


def fine_tune(fold, quotas, parent_path, weight, seed, folder, additional_epochs=20, *, variant) -> None:
    """Warm-start one paired training-only GAN, writing only new artifacts.

    ``fold.cfg`` must be the complete parent config. ``fold.context`` and
    ``fold.real`` contain eligible training endpoints; temporal positions are
    indices into these arrays, not raw ``fold.ids`` endpoint IDs.
    ``variant`` is required. This crossed comparison fixes weight to one; the
    original log_prev arm and lambda-zero control are reused, not fitted here.
    """
    torch.set_num_threads(4)
    parent_path, folder = Path(parent_path).resolve(), Path(folder).resolve()
    quotas = np.asarray(quotas)
    if not np.isfinite(weight) or float(weight) != 1.:
        raise ValueError("The crossed alignment experiment fixes temporal weight to one.")
    if variant not in ("raw_prev", "log_transition", "raw_transition"):
        raise ValueError("Only the three new crossed arms may be fitted; log_prev is reused.")
    if int(additional_epochs) != additional_epochs or additional_epochs <= 0:
        raise ValueError("additional_epochs must be a positive integer.")
    additional_epochs = int(additional_epochs)
    if folder.is_relative_to(parent_path.parent.parent):
        raise ValueError("Warm-start output must not be written inside the old parent profile.")
    if (folder / "training_complete.json").exists():
        raise FileExistsError("A completed fit already exists; the runner must reuse it.")
    if quotas.ndim != 1 or not np.isfinite(quotas).all() or (quotas < 0).any() or quotas.sum() <= 0:
        raise ValueError("Quotas must be a finite nonnegative vector with positive total.")

    reset_seed = int(seed) + 26011
    ex.seed_everything(reset_seed)
    saved = torch.load(parent_path, map_location=fold.device, weights_only=True)
    required = ["generator", "critic", "mapping", "config", "epoch",
                "class_objective_targets", "within_objective_targets"]
    if any(name not in saved for name in required) or int(saved["epoch"]) != 100:
        raise ValueError("A complete fixed epoch100 class_and_moments parent is required.")
    cfg = dict(saved["config"])
    if dict(fold.cfg) != cfg:
        raise ValueError("fold.cfg must match the complete saved parent config.")
    expected = {"reconstruction_weight": 2., "moment_weight": 5., "physics_weight": .2,
                "class_consistency_weight": 100., "within_class_weight": .1}
    for key, value in expected.items():
        if float(cfg[key]) != value:
            raise ValueError(f"Parent {key} changed from the frozen old objective.")
    if list(saved.get("primitive_names", [])) != list(joint.PRIMITIVES):
        raise ValueError("Parent primitive names do not match the frozen generator.")
    if len(quotas) != int(cfg["n_classes"]):
        raise ValueError("Quotas and parent AP class count differ.")
    np.testing.assert_allclose(np.asarray(cfg["gan_class_probabilities"]), quotas / quotas.sum(),
                               rtol=0., atol=1e-15)
    if int(cfg["critic_steps"]) <= 0 or int(cfg["batch_size"]) <= 0:
        raise ValueError("The frozen adversarial training configuration is invalid.")

    g = joint.BoundedGenerator(len(joint.PRIMITIVES), cfg,
                              saved["generator"]["class_means"].cpu().numpy()).to(fold.device)
    d = ex.Critic(fold.context.shape[1] * fold.context.shape[2], fold.real.shape[1], cfg).to(fold.device)
    g.load_state_dict(saved["generator"], strict=True)
    d.load_state_dict(saved["critic"], strict=True)
    _restore_frozen(fold.mapping, saved["mapping"], "mapping")
    class_loss = class_losses.APClassConsistency.from_fold(
        fold, margin=cfg["class_margin_cap"],
        margin_fraction=cfg.get("class_margin_fraction", .25), hinge_power=2)
    within_loss = class_losses.ClassMomentTargets.from_fold(
        fold, quotas, min_real_count=cfg.get("class_moment_min_real_count", 10),
        min_batch_count=cfg.get("class_moment_min_batch_count", 4))
    _restore_frozen(class_loss, saved["class_objective_targets"], "AP class target")
    _restore_frozen(within_loss, saved["within_objective_targets"], "within-class target")
    temporal = ConditionalTemporalTargets.from_fold(fold, quotas, variant)
    x = torch.as_tensor(fold.context, dtype=torch.float32, device=fold.device)
    y = torch.as_tensor(fold.real, dtype=torch.float32, device=fold.device)
    labels = torch.as_tensor(fold.labels, dtype=torch.long, device=fold.device)
    if len(x) != len(y) or len(y) != len(labels) or len(y) != len(fold.ids):
        raise ValueError("Eligible contexts, endpoint targets, AP labels and IDs must align.")
    sampling = torch.as_tensor(
        ex.generator_sampling_weights(fold.labels, cfg["gan_class_probabilities"]),
        dtype=torch.float32, device=fold.device)
    train_std = y.std(0, unbiased=False).clamp_min(1e-5)
    optg = torch.optim.Adam(g.parameters(), lr=cfg["lr"], betas=(0., .9))
    optd = torch.optim.Adam(d.parameters(), lr=cfg["lr"], betas=(0., .9))
    class_weight, within_weight = [float(cfg[key]) for key in
                                  ("class_consistency_weight", "within_class_weight")]
    probe_a = control.TrainingProbe(fold, quotas, int(seed), "A")
    probe_b = control.TrainingProbe(fold, quotas, int(seed), "B")

    # Construction initializes network parameters and can consume RNG. Reset
    # after all models, targets and private-RNG probes exist, before first order.
    ex.seed_everything(reset_seed)
    initial_hashes = dict(generator=_state_hash(g.state_dict()), critic=_state_hash(d.state_dict()),
                          mapping=_state_hash(fold.mapping.state_dict()),
                          class_targets=_state_hash(class_loss.state_dict()),
                          within_targets=_state_hash(within_loss.state_dict()),
                          temporal_targets=_state_hash(temporal.state_dict()))
    cpu_rng_hash = hashlib.sha256(torch.get_rng_state().cpu().numpy().tobytes()).hexdigest()
    cuda_rng_hashes = [hashlib.sha256(s.cpu().numpy().tobytes()).hexdigest()
                       for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    folder.mkdir(parents=True, exist_ok=True)
    ex.dump_json(folder / "warm_start_inventory.json", dict(
        parent_path=str(parent_path), parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        parent_epoch=100, final_epoch=100 + additional_epochs, seed=int(seed), reset_seed=reset_seed,
        temporal_weight=float(weight), variant=variant, additional_epochs=additional_epochs,
        initial_state_sha256=initial_hashes, initial_cpu_rng_sha256=cpu_rng_hash,
        initial_cuda_rng_sha256=cuda_rng_hashes,
        context_sha256=_array_hash(fold.context), real_sha256=_array_hash(fold.real),
        endpoint_ids_sha256=_array_hash(fold.ids), labels_sha256=_array_hash(fold.labels),
        sampling_sha256=_array_hash(sampling.detach().cpu().numpy()), quotas=quotas.tolist(),
        config=cfg, optimizer="New Adam; same old lr and betas=(0,0.9)",
        exact_continuation=False, optimizer_and_rng_not_saved_in_parent=True,
        no_extra_warmup=True, no_checkpoint_selection=True,
        temporal_positions="Eligible array positions, not raw context_id or AP label",
        scope="Real training prefix and original training A/B probe contexts only"))
    target_metadata = dict(temporal.metadata())
    if target_metadata.get("variant", variant) != variant:
        raise ValueError("Conditional temporal target metadata does not match the requested variant.")
    target_metadata["variant"] = variant
    ex.dump_json(folder / "temporal_loss_targets.json", target_metadata)
    ex.dump_json(folder / "probe_inventory_A.json", probe_a.metadata())
    ex.dump_json(folder / "probe_inventory_B.json", probe_b.metadata())
    g.train()
    d.train()
    logs = []
    for additional_epoch in range(1, additional_epochs + 1):
        epoch = 100 + additional_epoch
        order = torch.multinomial(sampling, len(x), replacement=True)
        records = []
        for ids in order.split(cfg["batch_size"]):
            c, actual, regime = x[ids], y[ids], labels[ids]
            for _ in range(cfg["critic_steps"]):
                with torch.no_grad():
                    fake, _ = fold.mapping(g(c, torch.randn(len(c), cfg["noise_dim"],
                                                          device=fold.device), regime))
                alpha = torch.rand(len(c), 1, device=fold.device)
                inter = (alpha * actual + (1 - alpha) * fake).requires_grad_(True)
                scores = d(c, inter, regime)
                grad = torch.autograd.grad(scores.sum(), inter, create_graph=True)[0]
                gp = (grad.norm(2, dim=1) - 1).square().mean()
                ld = d(c, fake, regime).mean() - d(c, actual, regime).mean() + cfg["gradient_penalty"] * gp
                optd.zero_grad(set_to_none=True)
                ld.backward()
                optd.step()
            for parameter in d.parameters():
                parameter.requires_grad_(False)
            fake, raw = fold.mapping(g(c, torch.randn(len(c), cfg["noise_dim"],
                                                     device=fold.device), regime))
            reconstruction = (torch.nn.functional.smooth_l1_loss(
                fake, actual, reduction="none") * d.weights).sum(1).mean()
            moments = ((fake.mean(0) - actual.mean(0)).square() * d.weights).sum()
            moments += ((fake.std(0, unbiased=False) - actual.std(0, unbiased=False)).square() * d.weights).sum()
            penalties = ex.physical_penalties(
                fake, train_std, 0, len(joint.FULL_NAMES) - 2, len(joint.FULL_NAMES) - 1,
                1., cfg["covariance_tolerance"], peak_standardize=True)
            adversarial = -d(c, fake, regime).mean()
            physics = cfg["peak_weight"] * penalties["peak"] + cfg["physics_weight"] * (
                penalties["diffusion"] + penalties["chemistry"])
            class_penalty = class_loss(raw, regime)
            within = within_loss.components(fake, regime)
            time_parts = temporal.components(raw, ids)
            total = adversarial + cfg["reconstruction_weight"] * reconstruction + cfg["moment_weight"] * moments + physics
            total += class_weight * class_penalty + within_weight * within["loss"]
            # Lambda zero is the same continued old objective. Computing its
            # deterministic diagnostics changes no RNG or model buffers.
            if weight > 0:
                total += float(weight) * time_parts["loss"]
            if not bool(torch.isfinite(total)):
                raise FloatingPointError(f"Nonfinite generator objective at epoch {epoch}.")
            optg.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 10.)
            optg.step()
            for parameter in d.parameters():
                parameter.requires_grad_(True)
            values = [total, adversarial, reconstruction, moments, penalties["peak"],
                      penalties["diffusion"], penalties["chemistry"], ld, gp,
                      class_penalty, within["loss"], within["mean"], within["std"],
                      within["represented_classes"], time_parts["loss"], time_parts["mean"],
                      time_parts["delta_cov"], time_parts["history_cov"], time_parts["represented_groups"]]
            records.append([float(value.detach()) for value in values])
        means = np.mean(records, axis=0)
        logs.append(dict(epoch=epoch, additional_epoch=additional_epoch, phase="warm_start_adversarial",
                         temporal_weight=float(weight), variant=variant, **dict(zip(LOSS_COLUMNS, means))))
        pd.DataFrame(logs).to_csv(folder / "training_losses.csv", index=False)
        if additional_epoch % 5 == 0 or additional_epoch == additional_epochs:
            print(f"alignment_train variant={variant} fold={getattr(fold, 'name', '')} seed={seed} "
                  f"weight={weight:g} epoch={epoch} Lg={means[0]:.5f} "
                  f"class={means[9]:.6f} within={means[10]:.5f} temporal={means[14]:.5f}", flush=True)

    # Mapping and target buffers are fixed through every added epoch.
    for name, module in [("mapping", fold.mapping), ("class_targets", class_loss),
                         ("within_targets", within_loss), ("temporal_targets", temporal)]:
        if _state_hash(module.state_dict()) != initial_hashes[name]:
            raise RuntimeError(f"Frozen {name} buffers changed during warm-start training.")
    final_epoch = 100 + additional_epochs
    record_a, record_b = probe_a.evaluate(g, final_epoch), probe_b.evaluate(g, final_epoch)
    ex.dump_json(folder / "probe_A_scores.json", [record_a])
    ex.dump_json(folder / "probe_B_audit.json", [record_b])
    checkpoint = dict(
        generator=control.frozen_state(g), critic=control.frozen_state(d),
        mapping=control.frozen_state(fold.mapping), config=cfg, epoch=final_epoch,
        primitive_names=joint.PRIMITIVES,
        class_objective_targets=control.frozen_state(class_loss),
        within_objective_targets=control.frozen_state(within_loss),
        temporal_objective_targets=control.frozen_state(temporal),
        parent_path=str(parent_path), weight=float(weight), variant=variant, seed=int(seed), reset_seed=reset_seed,
        optimizer_generator=optg.state_dict(), optimizer_critic=optd.state_dict(),
        initial_state_sha256=initial_hashes, exact_continuation=False)
    torch.save(checkpoint, folder / "checkpoint.pt")
    ex.dump_json(folder / "training_complete.json", dict(
        completed=True, actualGANfit=1, actual_gan_fits=1,
        seed=int(seed), reset_seed=reset_seed, temporal_weight=float(weight), variant=variant,
        parent_path=str(parent_path), parent_epoch=100, epoch=final_epoch,
        epochs=additional_epochs, additional_epochs=additional_epochs,
        final_checkpoint="checkpoint.pt", final_checkpoint_only=True,
        class_consistency_weight=class_weight, within_class_weight=within_weight,
        original_reconstruction_weight=cfg["reconstruction_weight"],
        original_global_moment_weight=cfg["moment_weight"], original_physics_weight=cfg["physics_weight"],
        original_peak_weight=cfg["peak_weight"], optimizer_states_saved=True,
        exact_continuation=False, new_adam_optimizers=True, no_extra_warmup=True,
        lambda_zero_is_new_fit=False, lambda_zero_control_reused=True, old_log_prev_reused=True,
        initial_state_sha256=initial_hashes,
        probe_A_qualified=bool(record_a["qualified"]), probe_B_qualified=bool(record_b["qualified"]),
        probes_used_for_selection=False, original_probe_score_unchanged=True,
        frozen_buffers_unchanged=True, no_validation_access=True, no_test_access=True))
    print(f"alignment_complete variant={variant} seed={seed} weight={weight:g} epoch={final_epoch} "
          f"A_pass={record_a['qualified']} B_pass={record_b['qualified']}", flush=True)
