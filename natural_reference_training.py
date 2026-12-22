"""Natural-reference RI direction and sparse chemistry mean ablations.

The original optimizer, sampling, critic, warmup and training probe order are
preserved. New penalties enter only the adversarial generator stage. Their
coefficients never enter the common A/B checkpoint scoring function.
"""
from __future__ import annotations

import gan_checkpoint_control as control
import natural_reference_losses as reference_losses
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
                    "within_class_std", "within_represented_classes", "reference_chemistry",
                    "reference_covariance", "reference_scaled_covariance", "sparse_chemical_mean",
                    "sparse_represented_classes"]


weighted_moments=control.weighted_moments
weighted_corr=control.weighted_corr

class NaturalTrainingProbe:
    def __init__(self,fold,quotas,seed,bank):
        self.fold,self.quotas,self.bank=fold,np.asarray(quotas),bank
        self.classes=np.flatnonzero(self.quotas)
        self.natural_counts=np.bincount(fold.labels,minlength=len(quotas))
        if np.any((self.natural_counts>0)&(self.quotas<=0)):
            raise ValueError("Natural reference requires positive quotas for every real class")
        per_class=256 if bank=="A" else 128
        offset=7301 if bank=="A" else 17301
        rng=np.random.default_rng(seed+offset)
        ids=np.concatenate([rng.choice(np.flatnonzero(fold.labels==c),size=per_class,replace=True) for c in self.classes])
        self.labels=np.repeat(self.classes,per_class)
        self.endpoint_ids=fold.ids[ids]
        self.context=torch.as_tensor(fold.context[ids],dtype=torch.float32,device=fold.device)
        self.actual=torch.as_tensor(fold.real[ids],dtype=torch.float32,device=fold.device)
        generator=torch.Generator(device=fold.device)
        generator.manual_seed(seed+offset)
        self.noise=torch.randn(len(ids),fold.cfg["noise_dim"],generator=generator,device=fold.device)
        self.target_weights=torch.full((len(joint.FULL_NAMES),),.5/(len(joint.FULL_NAMES)-1),device=fold.device)
        self.target_weights[0]=.5

    def metadata(self):
        return dict(bank=self.bank,probe_rows=len(self.labels),active_classes=self.classes.tolist(),
            histories_participate_in_training=True,maximum_endpoint_id=int(self.endpoint_ids.max()),
            endpoint_ids=self.endpoint_ids.tolist(),labels=self.labels.tolist(),
            selection_score_reconstruction_weight=1.,selection_score_moment_weight=5.,
            scope="Training diagnostic only; bank B never selects or reselects a checkpoint",
            ri_gate_reference="Natural training class frequency", original_ri_gate_also_reported=True)

    def evaluate(self,g,epoch):
        modes=[(module,module.training) for module in g.modules()]
        g.eval()
        try:
            fake_parts,raw_parts=[],[]
            with torch.no_grad():
                for indices in np.array_split(np.arange(len(self.labels)),max(1,(len(self.labels)+511)//512)):
                    regime=torch.as_tensor(self.labels[indices],dtype=torch.long,device=self.fold.device)
                    fake,raw=self.fold.mapping(g(self.context[indices],self.noise[indices],regime))
                    fake_parts.append(fake);raw_parts.append(raw)
                fake=torch.cat(fake_parts);raw=torch.cat(raw_parts)
                frame=pd.DataFrame(raw.cpu().numpy(),columns=joint.FULL_NAMES)
                finite=np.isfinite(frame.to_numpy()).all(axis=1)
                assigned=np.full(len(frame),-1,dtype=int)
                if finite.any():
                    assigned[finite]=ex.classify_generated(frame.loc[finite],self.fold.selected,self.fold.centers,self.fold.cluster)
                good=finite&(assigned==self.labels)
                class_counts=np.array([good[self.labels==c].sum() for c in self.classes])
                result=dict(epoch=epoch,bank=self.bank,finite=bool(finite.all()),
                    covered_active_classes=int((class_counts>0).sum()),n_active_classes=len(self.classes),
                    minimum_class_matching_fraction=float(min(class_counts/np.array([(self.labels==c).sum() for c in self.classes]))),
                    qualified=False,score=None,accepted_probe_rows=int(good.sum()))
                if not finite.all() or (class_counts==0).any():
                    result["reason"]="nonfinite output or an active class has zero matched probe candidates"
                    return result
                # Match the final quota distribution AFTER class rejection,
                # rather than treating the unfiltered class-balanced pool as it.
                weight=np.zeros(len(frame),dtype=float)
                for c,count in zip(self.classes,class_counts):
                    weight[good&(self.labels==c)]=self.quotas[c]/count
                weight=weight/weight.sum()
                fw=torch.as_tensor(weight,dtype=torch.float32,device=self.fold.device)
                reconstruction=(torch.nn.functional.smooth_l1_loss(fake,self.actual,reduction="none")*self.target_weights).sum(1)
                reconstruction=(reconstruction*fw).sum()
                fm,fs=weighted_moments(fake,fw)
                am,ass=weighted_moments(self.actual,fw)
                moments=(((fm-am).square()+(fs-ass).square())*self.target_weights).sum()
                score=float((reconstruction+5.*moments).cpu())
                y=frame.PM25.to_numpy(dtype=np.float64)
                di=frame.DI.to_numpy(dtype=np.float64)
                ri=frame.RI_proxy.to_numpy(dtype=np.float64)
                corr_di=weighted_corr(y,di,weight);corr_ri=weighted_corr(y,ri,weight)
                peak_rate=float(np.dot(weight,y>self.fold.cfg["pm_maximum"]))
                domain=bool(frame.RH.between(0,100).all() and frame.TCC.between(0,1).all()
                    and (frame[["PM25","MDA8","NO2","BLH","SLP","SSR","T2m","TP"]].to_numpy()>=0).all())
                natural_weight=np.zeros(len(frame),dtype=float)
                for c,count in zip(self.classes,class_counts):
                    natural_weight[good&(self.labels==c)]=self.natural_counts[c]/count
                natural_weight/=natural_weight.sum()
                natural_corr_ri=weighted_corr(y,ri,natural_weight)
                natural_cov_ri=float(np.dot(natural_weight,(y-np.dot(natural_weight,y))*(ri-np.dot(natural_weight,ri))))
                original_qualified=bool(np.isfinite(score) and domain and peak_rate==0 and
                    corr_di is not None and corr_di<=0 and corr_ri is not None and corr_ri>=0)
                qualified=bool(np.isfinite(score) and domain and peak_rate==0 and
                    corr_di is not None and corr_di<=0 and natural_corr_ri is not None and natural_corr_ri>=0)
                result.update(score=score,reconstruction=float(reconstruction.cpu()),moments=float(moments.cpu()),
                    corr_pm_di=corr_di,corr_pm_ri_proxy=corr_ri,peak_exceedance_rate=peak_rate,
                    domain_passed=domain,qualified=qualified,
                    original_qualified=original_qualified,natural_reference_corr_pm_ri=natural_corr_ri,
                    natural_reference_cov_pm_ri=natural_cov_ri,
                    reason="passed" if qualified else "physical direction or numerical guard failed")
                return result
        finally:
            for module,mode in modes:
                module.training=mode



def train_natural_reference(fold, quotas, cfg, seed, folder):
    """Use unchanged probe score with a declared natural-reference RI gate."""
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
    reference_loss = reference_losses.NaturalReferenceRI(fold.labels, quotas, train_std.detach().cpu().numpy(),
        pm_index=0, ri_index=len(joint.FULL_NAMES)-1, tolerance=cfg["covariance_tolerance"]).to(fold.device)
    sparse_loss = reference_losses.SparseChemicalMeanTargets(fold.real, fold.labels, quotas,
        chemical_indices=(joint.FULL_NAMES.index("MDA8"), joint.FULL_NAMES.index("NO2")),
        rare_threshold=10, min_batch_count=2).to(fold.device)
    sparse_weight = float(cfg["sparse_chemical_mean_weight"])
    class_weight = float(cfg.get("class_consistency_weight", 0.))
    within_weight = float(cfg.get("within_class_weight", 0.))
    if not np.isfinite([class_weight, within_weight, sparse_weight]).all() or min(class_weight, within_weight, sparse_weight) < 0:
        raise ValueError("Objective weights must be finite and nonnegative.")
    probe_a = NaturalTrainingProbe(fold, quotas, seed, "A")
    probe_b = NaturalTrainingProbe(fold, quotas, seed, "B")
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
    ex.dump_json(folder/"reference_loss_targets.json", dict(
        real_counts=np.bincount(fold.labels, minlength=len(quotas)).tolist(), quotas=np.asarray(quotas).tolist(),
        ri_reference="Training natural class frequencies via n_c/q_c importance weights",
        direction="DI quota-weighted covariance<=0; RI natural-reference covariance>=0",
        fixed_real_training_std=train_std.detach().cpu().tolist(), tolerance=cfg["covariance_tolerance"],
        sparse_chemical_mean_weight=sparse_weight, sparse_fields=["MDA8","NO2"],
        sparse_real_count_range=[2,9], sparse_min_batch_count=2,
        sparse_reliability="n_c/10, multiplies class error; represented sparse quotas normalize before reliability",
        original_RI_sign_gate_reported_separately=True))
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
            reference_parts = reference_loss.components(fake, regime) if not warm else dict(
                loss=fake.new_zeros(()), covariance=fake.new_zeros(()), scaled_covariance=fake.new_zeros(()))
            physics = (cfg["peak_weight"]*penalties["peak"]+cfg["physics_weight"]*(penalties["diffusion"]+reference_parts["loss"])) if not warm else fake.new_zeros(())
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
            sparse_penalty, sparse_classes = fake.new_zeros(()), fake.new_zeros(())
            if not warm and sparse_weight>0:
                sparse_parts=sparse_loss.components(fake,regime)
                sparse_penalty=sparse_parts["loss"]
                sparse_classes=sparse_parts["represented_classes"]
                total=total+sparse_weight*sparse_penalty
            optg.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 10.)
            optg.step()
            for parameter in d.parameters():
                parameter.requires_grad_(True)
            records.append([float(v.detach()) for v in [total, adversarial, reconstruction, moments,
                penalties["peak"], penalties["diffusion"], penalties["chemistry"], last_ld, last_gp,
                class_penalty, within_penalty, within_mean, within_std, within_classes,
                reference_parts["loss"],reference_parts["covariance"],reference_parts["scaled_covariance"],
                sparse_penalty,sparse_classes]])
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
                within_objective_targets=control.frozen_state(within_loss),
                reference_ri_targets=control.frozen_state(reference_loss),
                sparse_mean_targets=control.frozen_state(sparse_loss)), checkpoints/f"epoch_{epoch+1:03d}.pt")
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
        original_global_moment_weight=cfg["moment_weight"], original_physics_weight=cfg["physics_weight"],
        sparse_chemical_mean_weight=sparse_weight, calibrated_reference_constraint=True))
    return choice
