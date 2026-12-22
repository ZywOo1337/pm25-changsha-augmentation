"""Paired class objectives added to the frozen physical GAN training route.

The original optimizer, sampling, critic, warmup and training probe order are
preserved. New penalties enter only the adversarial generator stage. Their
coefficients never enter the common A/B checkpoint scoring function.
"""
from __future__ import annotations

import gan_checkpoint_control as control
import class_consistency_losses as losses
import full_environment_gan as joint
import run_experiment as ex
import numpy as np
import pandas as pd
import torch

DENSE_CANDIDATE_EPOCHS = [25, 30, 35, 40, 60, 80, 100]
OLD_LOSS_COLUMNS = ["generator_total", "adversarial", "reconstruction", "moments",
                    "peak", "diffusion", "chemistry", "critic_loss", "gradient_penalty"]
NEW_LOSS_COLUMNS = ["class_consistency", "within_class_moments", "within_class_mean",
                    "within_class_std", "within_represented_classes"]


def train_with_consistency(fold, quotas, cfg, seed, folder):
    """Return the unchanged train-only checkpoint choice; save all failures."""
    ex.seed_everything(seed)
    means = np.stack([fold.real[fold.labels == c, :len(joint.PRIMITIVES)].mean(0)
                      for c in range(cfg["n_classes"])])
    g = joint.BoundedGenerator(len(joint.PRIMITIVES), cfg, means).to(fold.device)
    d = ex.Critic(fold.context.shape[1]*fold.context.shape[2], fold.real.shape[1], cfg).to(fold.device)
    x = torch.as_tensor(fold.context, dtype=torch.float32, device=fold.device)
    y = torch.as_tensor(fold.real, dtype=torch.float32, device=fold.device)
    labels = torch.as_tensor(fold.labels, dtype=torch.long, device=fold.device)
    sampling = torch.as_tensor(ex.generator_sampling_weights(fold.labels, cfg["gan_class_probabilities"]),
                               dtype=torch.float32, device=fold.device)
    train_std = y.std(0, unbiased=False).clamp_min(1e-5)
    optg = torch.optim.Adam(g.parameters(), lr=cfg["lr"], betas=(0., .9))
    optd = torch.optim.Adam(d.parameters(), lr=cfg["lr"], betas=(0., .9))
    class_loss = losses.APClassConsistency.from_fold(fold, margin=cfg["class_margin_cap"],
                                                     margin_fraction=cfg.get("class_margin_fraction", .25), hinge_power=2)
    within_loss = losses.ClassMomentTargets.from_fold(fold, quotas,
        min_real_count=cfg.get("class_moment_min_real_count", 10),
        min_batch_count=cfg.get("class_moment_min_batch_count", 4))
    class_weight = float(cfg.get("class_consistency_weight", 0.))
    within_weight = float(cfg.get("within_class_weight", 0.))
    if not np.isfinite([class_weight, within_weight]).all() or min(class_weight, within_weight) < 0:
        raise ValueError("Objective weights must be finite and nonnegative.")
    probe_a = control.TrainingProbe(fold, quotas, seed, "A")
    probe_b = control.TrainingProbe(fold, quotas, seed, "B")
    folder.mkdir(parents=True, exist_ok=True)
    ex.dump_json(folder/"probe_inventory_A.json", probe_a.metadata())
    ex.dump_json(folder/"probe_inventory_B.json", probe_b.metadata())
    ex.dump_json(folder/"class_loss_targets.json", dict(
        class_margin_cap=float(cfg["class_margin_cap"]),
        class_margins=class_loss.class_margins.cpu().tolist(),
        center_separation=class_loss.center_separation.cpu().tolist(),
        real_counts=within_loss.real_counts.cpu().tolist(),
        eligible_within_classes=within_loss.eligible_classes.cpu().tolist(),
        class_means=within_loss.class_means.cpu().tolist(),
        class_population_variances=within_loss.class_variances.cpu().tolist(),
        mean_scale=within_loss.mean_scale.cpu().tolist(),
        std_scale=within_loss.std_scale.cpu().tolist(), quotas=np.asarray(quotas).tolist(),
        weights=dict(class_consistency=class_weight, within_class=within_weight),
        minibatch_variance="Unbiased centered SS/(n-1); real class target uses empirical population variance",
        dimensional_weights="PM25=.5, remaining 20 outputs=.5/20",
        within_std_scale="max(class_population_std, .1*global_eligible_real_std, 1e-5)",
        targets_scope="Eligible training endpoints only; no validation or test labels",
        checkpoint_score_unchanged=True))
    checkpoints = folder/"checkpoints"
    checkpoints.mkdir(exist_ok=True)
    logs, audit_a, audit_b = [], [], []
    for epoch in range(cfg["pretrain_epochs"]+cfg["epochs"]):
        warm = epoch < cfg["pretrain_epochs"]
        order = torch.multinomial(sampling, len(x), replacement=True)
        records = []
        for ids in order.split(cfg["batch_size"]):
            c, actual, regime = x[ids], y[ids], labels[ids]
            last_ld, last_gp = actual.new_zeros(()), actual.new_zeros(())
            if not warm:
                for _ in range(cfg["critic_steps"]):
                    with torch.no_grad():
                        fake, _ = fold.mapping(g(c, torch.randn(len(c), cfg["noise_dim"], device=fold.device), regime))
                    alpha = torch.rand(len(c), 1, device=fold.device)
                    inter = (alpha*actual+(1-alpha)*fake).requires_grad_(True)
                    scores = d(c, inter, regime)
                    grad = torch.autograd.grad(scores.sum(), inter, create_graph=True)[0]
                    last_gp = (grad.norm(2, dim=1)-1).square().mean()
                    last_ld = d(c, fake, regime).mean()-d(c, actual, regime).mean()+cfg["gradient_penalty"]*last_gp
                    optd.zero_grad(set_to_none=True)
                    last_ld.backward()
                    optd.step()
            for parameter in d.parameters():
                parameter.requires_grad_(False)
            fake, raw = fold.mapping(g(c, torch.randn(len(c), cfg["noise_dim"], device=fold.device), regime))
            reconstruction = (torch.nn.functional.smooth_l1_loss(fake, actual, reduction="none")*d.weights).sum(1).mean()
            moments = ((fake.mean(0)-actual.mean(0)).square()*d.weights).sum()
            moments += ((fake.std(0, unbiased=False)-actual.std(0, unbiased=False)).square()*d.weights).sum()
            penalties = ex.physical_penalties(fake, train_std, 0, len(joint.FULL_NAMES)-2, len(joint.FULL_NAMES)-1,
                1., cfg["covariance_tolerance"], peak_standardize=True)
            adversarial = -d(c, fake, regime).mean() if not warm else fake.new_zeros(())
            physics = (cfg["peak_weight"]*penalties["peak"]+cfg["physics_weight"]*(penalties["diffusion"]+penalties["chemistry"])) if not warm else fake.new_zeros(())
            total = reconstruction if warm else adversarial+cfg["reconstruction_weight"]*reconstruction+cfg["moment_weight"]*moments+physics
            class_penalty = fake.new_zeros(())
            within_penalty, within_mean, within_std, within_classes = [fake.new_zeros(()) for _ in range(4)]
            if not warm and class_weight > 0:
                class_penalty = class_loss(raw, regime)
                total = total+class_weight*class_penalty
            if not warm and within_weight > 0:
                within_parts = within_loss.components(fake, regime)
                within_penalty, within_mean, within_std = [within_parts[key] for key in ("loss", "mean", "std")]
                within_classes = within_parts["represented_classes"]
                total = total+within_weight*within_penalty
            optg.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 10.)
            optg.step()
            for parameter in d.parameters():
                parameter.requires_grad_(True)
            records.append([float(v.detach()) for v in [total, adversarial, reconstruction, moments,
                penalties["peak"], penalties["diffusion"], penalties["chemistry"], last_ld, last_gp,
                class_penalty, within_penalty, within_mean, within_std, within_classes]])
        means_epoch = np.mean(records, axis=0)
        logs.append(dict(epoch=epoch+1, phase="pretrain" if warm else "adversarial",
                         **dict(zip(OLD_LOSS_COLUMNS+NEW_LOSS_COLUMNS, means_epoch))))
        if (epoch+1)%20 == 0:
            print(f"class_train seed={seed} class_weight={class_weight} within_weight={within_weight} epoch={epoch+1} "
                  f"Lg={means_epoch[0]:.5f} recon={means_epoch[2]:.5f} RI={means_epoch[6]:.5f} "
                  f"class={means_epoch[9]:.6f} within={means_epoch[10]:.5f}", flush=True)
        if epoch+1 in DENSE_CANDIDATE_EPOCHS:
            record_a = probe_a.evaluate(g, epoch+1)
            record_b = probe_b.evaluate(g, epoch+1)
            audit_a.append(record_a)
            audit_b.append(record_b)
            torch.save(dict(generator=control.frozen_state(g), critic=control.frozen_state(d),
                mapping=control.frozen_state(fold.mapping), config=cfg, epoch=epoch+1,
                primitive_names=joint.PRIMITIVES, class_objective_targets=control.frozen_state(class_loss),
                within_objective_targets=control.frozen_state(within_loss)), checkpoints/f"epoch_{epoch+1:03d}.pt")
            print(f"class_probe epoch={epoch+1} A_pass={record_a['qualified']} A_score={record_a['score']} "
                  f"B_pass={record_b['qualified']}", flush=True)
    pd.DataFrame(logs).to_csv(folder/"training_losses.csv", index=False)
    ex.dump_json(folder/"probe_A_scores.json", audit_a)
    ex.dump_json(folder/"probe_B_audit.json", audit_b)
    selected = control.choose_checkpoint(audit_a)
    choice = dict(selection_uses_bank="A", audit_bank_B_does_not_reselect=True,
        selected_epoch=None if selected is None else selected["epoch"], qualified_checkpoint_exists=selected is not None,
        reason="No qualified training-probe checkpoint" if selected is None else
               "Lowest fixed reconstruction+5*moments score among qualified A checkpoints; earliest epoch breaks ties")
    ex.dump_json(folder/"checkpoint_choice.json", choice)
    ex.dump_json(folder/"training_complete.json", dict(completed=True, seed=seed, epochs=len(logs),
        checkpoint_candidates=DENSE_CANDIDATE_EPOCHS, class_consistency_weight=class_weight,
        within_class_weight=within_weight, new_penalties_inactive_during_warmup=True,
        original_global_moment_weight=cfg["moment_weight"], original_physics_weight=cfg["physics_weight"]))
    return choice
