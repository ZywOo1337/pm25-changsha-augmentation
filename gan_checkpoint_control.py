"""Frozen training-only GAN probes, independent audit bank and checkpoint choice.

Critic scores and downstream validation errors never enter the selector.
Both reconstruction settings use exactly the same probe scoring coefficients.
"""
from __future__ import annotations

from pathlib import Path

import full_environment_gan as joint
import run_experiment as ex
import numpy as np
import pandas as pd
import torch

CANDIDATE_EPOCHS=[40,60,80,100]


def choose_checkpoint(records):
    eligible=[r for r in records if r.get("qualified") and r.get("score") is not None and np.isfinite(r["score"])]
    return min(eligible,key=lambda r:(r["score"],r["epoch"])) if eligible else None


def weighted_moments(values,weights):
    mean=(values*weights[:,None]).sum(0)
    std=((values-mean).square()*weights[:,None]).sum(0).clamp_min(0).sqrt()
    return mean,std


def weighted_corr(a,b,w):
    a=a-np.dot(w,a);b=b-np.dot(w,b)
    denominator=np.sqrt(np.dot(w,a*a)*np.dot(w,b*b))
    return float(np.dot(w,a*b)/denominator) if denominator>1e-14 else None


class TrainingProbe:
    def __init__(self,fold,quotas,seed,bank):
        self.fold,self.quotas,self.bank=fold,np.asarray(quotas),bank
        self.classes=np.flatnonzero(self.quotas)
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
            scope="Training diagnostic only; bank B never selects or reselects a checkpoint")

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
                qualified=bool(np.isfinite(score) and domain and peak_rate==0 and
                    corr_di is not None and corr_di<=0 and corr_ri is not None and corr_ri>=0)
                result.update(score=score,reconstruction=float(reconstruction.cpu()),moments=float(moments.cpu()),
                    corr_pm_di=corr_di,corr_pm_ri_proxy=corr_ri,peak_exceedance_rate=peak_rate,
                    domain_passed=domain,qualified=qualified,
                    reason="passed" if qualified else "physical direction or numerical guard failed")
                return result
        finally:
            for module,mode in modes:
                module.training=mode


def frozen_state(module):
    return {name:value.detach().cpu().clone() for name,value in module.state_dict().items()}


def train_with_checkpoints(fold,quotas,cfg,seed,folder):
    ex.seed_everything(seed)
    means=np.stack([fold.real[fold.labels==c,:len(joint.PRIMITIVES)].mean(0) for c in range(cfg["n_classes"])])
    g=joint.BoundedGenerator(len(joint.PRIMITIVES),cfg,means).to(fold.device)
    d=ex.Critic(fold.context.shape[1]*fold.context.shape[2],fold.real.shape[1],cfg).to(fold.device)
    x=torch.as_tensor(fold.context,dtype=torch.float32,device=fold.device)
    y=torch.as_tensor(fold.real,dtype=torch.float32,device=fold.device)
    labels=torch.as_tensor(fold.labels,dtype=torch.long,device=fold.device)
    sampling=torch.as_tensor(ex.generator_sampling_weights(fold.labels,cfg["gan_class_probabilities"]),dtype=torch.float32,device=fold.device)
    train_std=y.std(0,unbiased=False).clamp_min(1e-5)
    optg=torch.optim.Adam(g.parameters(),lr=cfg["lr"],betas=(0.,.9))
    optd=torch.optim.Adam(d.parameters(),lr=cfg["lr"],betas=(0.,.9))
    probe_a=TrainingProbe(fold,quotas,seed,"A")
    probe_b=TrainingProbe(fold,quotas,seed,"B")
    folder.mkdir(parents=True,exist_ok=True)
    ex.dump_json(folder/"probe_inventory_A.json",probe_a.metadata())
    ex.dump_json(folder/"probe_inventory_B.json",probe_b.metadata())
    checkpoints=folder/"checkpoints";checkpoints.mkdir(exist_ok=True)
    logs,audit_a,audit_b=[],[],[]
    for epoch in range(cfg["pretrain_epochs"]+cfg["epochs"]):
        warm=epoch<cfg["pretrain_epochs"]
        order=torch.multinomial(sampling,len(x),replacement=True)
        records=[]
        for ids in order.split(cfg["batch_size"]):
            c,actual,regime=x[ids],y[ids],labels[ids]
            last_ld,last_gp=actual.new_zeros(()),actual.new_zeros(())
            if not warm:
                for _ in range(cfg["critic_steps"]):
                    with torch.no_grad():
                        fake,_=fold.mapping(g(c,torch.randn(len(c),cfg["noise_dim"],device=fold.device),regime))
                    alpha=torch.rand(len(c),1,device=fold.device)
                    inter=(alpha*actual+(1-alpha)*fake).requires_grad_(True)
                    scores=d(c,inter,regime)
                    grad=torch.autograd.grad(scores.sum(),inter,create_graph=True)[0]
                    last_gp=(grad.norm(2,dim=1)-1).square().mean()
                    last_ld=d(c,fake,regime).mean()-d(c,actual,regime).mean()+cfg["gradient_penalty"]*last_gp
                    optd.zero_grad(set_to_none=True);last_ld.backward();optd.step()
            for parameter in d.parameters():
                parameter.requires_grad_(False)
            fake,_=fold.mapping(g(c,torch.randn(len(c),cfg["noise_dim"],device=fold.device),regime))
            reconstruction=(torch.nn.functional.smooth_l1_loss(fake,actual,reduction="none")*d.weights).sum(1).mean()
            moments=((fake.mean(0)-actual.mean(0)).square()*d.weights).sum()
            moments+=((fake.std(0,unbiased=False)-actual.std(0,unbiased=False)).square()*d.weights).sum()
            penalties=ex.physical_penalties(fake,train_std,0,len(joint.FULL_NAMES)-2,len(joint.FULL_NAMES)-1,
                1.,cfg["covariance_tolerance"],peak_standardize=True)
            adversarial=-d(c,fake,regime).mean() if not warm else fake.new_zeros(())
            physics=cfg["peak_weight"]*penalties["peak"]+cfg["physics_weight"]*(penalties["diffusion"]+penalties["chemistry"]) if not warm else fake.new_zeros(())
            total=reconstruction if warm else adversarial+cfg["reconstruction_weight"]*reconstruction+cfg["moment_weight"]*moments+physics
            optg.zero_grad(set_to_none=True);total.backward();torch.nn.utils.clip_grad_norm_(g.parameters(),10.);optg.step()
            for parameter in d.parameters():
                parameter.requires_grad_(True)
            records.append([float(v.detach()) for v in [total,adversarial,reconstruction,moments,penalties["peak"],penalties["diffusion"],penalties["chemistry"],last_ld,last_gp]])
        means_epoch=np.mean(records,axis=0)
        logs.append(dict(epoch=epoch+1,phase="pretrain" if warm else "adversarial",
            **dict(zip(["generator_total","adversarial","reconstruction","moments","peak","diffusion","chemistry","critic_loss","gradient_penalty"],means_epoch))))
        if (epoch+1)%20==0:
            print(f"checkpoint_train seed={seed} recon={cfg['reconstruction_weight']} epoch={epoch+1} Lg={means_epoch[0]:.5f} recon={means_epoch[2]:.5f} RI={means_epoch[6]:.5f}",flush=True)
        if epoch+1 in CANDIDATE_EPOCHS:
            record_a=probe_a.evaluate(g,epoch+1)
            record_b=probe_b.evaluate(g,epoch+1)
            audit_a.append(record_a);audit_b.append(record_b)
            torch.save(dict(generator=frozen_state(g),critic=frozen_state(d),mapping=frozen_state(fold.mapping),
                config=cfg,epoch=epoch+1,primitive_names=joint.PRIMITIVES),checkpoints/f"epoch_{epoch+1:03d}.pt")
            print(f"probe epoch={epoch+1} A_pass={record_a['qualified']} A_score={record_a['score']} B_pass={record_b['qualified']}",flush=True)
    pd.DataFrame(logs).to_csv(folder/"training_losses.csv",index=False)
    ex.dump_json(folder/"probe_A_scores.json",audit_a)
    ex.dump_json(folder/"probe_B_audit.json",audit_b)
    selected=choose_checkpoint(audit_a)
    choice=dict(selection_uses_bank="A",audit_bank_B_does_not_reselect=True,
        selected_epoch=None if selected is None else selected["epoch"],
        qualified_checkpoint_exists=selected is not None,
        reason="No qualified training-probe checkpoint" if selected is None else "Lowest fixed reconstruction+5*moments score among qualified A checkpoints; earliest epoch breaks ties")
    ex.dump_json(folder/"checkpoint_choice.json",choice)
    ex.dump_json(folder/"training_complete.json",dict(completed=True,seed=seed,epochs=len(logs),checkpoint_candidates=CANDIDATE_EPOCHS))
    return choice


def load_checkpoint(path,fold):
    saved=torch.load(path,map_location=fold.device,weights_only=True)
    g=joint.BoundedGenerator(len(joint.PRIMITIVES),saved["config"],saved["generator"]["class_means"].cpu().numpy()).to(fold.device)
    g.load_state_dict(saved["generator"]);g.eval()
    return g,saved["config"]
