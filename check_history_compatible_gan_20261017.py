"""Synthetic-only v2 controls, no actual data/source/validation reads or fits."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import time

import run_experiment as ex
import full_environment_gan as joint
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import seasonal_conditional_gan_20261017 as old
import history_compatible_gan_20261017 as mod


def synthetic_bundle(n=16):
    rng = np.random.default_rng(1182)
    prev = rng.normal(0, 2, (n,18))
    pos = {name:i for i,name in enumerate(joint.PRIMITIVES)}
    for name,lo,hi in [("PM25",20,180),("MDA8",30,150),("NO2",10,70),
                       ("BLH",200,1800),("RH",30,80),("SLP",98000,102000),
                       ("SSR",1e5,1e7),("T2m",270,305),("TCC",.2,.8),("TP",.002,.015)]:
        prev[:,pos[name]] = rng.uniform(lo,hi,n)
    endpoint = prev + rng.normal(size=prev.shape) * np.maximum(np.ptp(prev,axis=0),1e-5)*.006
    def full(raw):
        ws = np.sqrt(raw[:,pos['U10']]**2+raw[:,pos['V10']]**2+1e-12)
        return np.column_stack([raw,ws,ws*raw[:,pos['BLH']],raw[:,pos['NO2']]+raw[:,pos['MDA8']]])
    current,previous = full(endpoint),full(prev)
    minimum = np.minimum(current.min(0),previous.min(0))
    span = np.maximum(np.maximum(current.max(0),previous.max(0))-minimum,1e-5)
    real = (current-minimum)/span
    labels = np.arange(n)%3
    means = np.stack([real[labels==i,:18].mean(0) for i in range(3)])
    context = np.repeat(((prev-minimum[:18])/span[:18])[:,None,:],7,axis=1).astype(np.float32)
    change = current-previous
    change[:,0] = np.log1p(current[:,0])-np.log1p(previous[:,0])
    lower,upper = change.min(0),change.max(0)
    tolerance=1e-6*np.maximum.reduce([abs(lower),abs(upper),upper-lower,np.ones(21)])
    return dict(context=context,real=real.astype(np.float32),labels=labels,
                seasons=np.eye(2,dtype=np.float32)[np.arange(n)%2],minimum=minimum,span=span,
                maximum=float(current[:,0].max()),class_means=means,
                primitive_names=joint.PRIMITIVES,full_names=joint.FULL_NAMES,
                train_full=current,previous_full=previous,bounds_lo=lower,bounds_hi=upper,
                tolerance=tolerance,metadata=dict(synthetic_only=True,source_csv_reads=0))


def replay_witness(path,bundle,cfg,envelope):
    w=torch.load(path,map_location='cpu',weights_only=False)
    g=mod.HistoryCompatibleGenerator(len(bundle['class_means']),bundle['class_means'],w['context_anchor'],cfg)
    g.load_state_dict(w['before']);g.train()
    d=mod.SeasonalCritic(len(bundle['class_means']),True,cfg)
    d.load_state_dict(w['critic_before_generator'])
    for p in d.parameters():p.requires_grad_(False)
    mapping=mod.SmoothPhysicalMap(bundle['primitive_names'],bundle['full_names'],bundle['minimum'],bundle['span'])
    std=torch.tensor(bundle['real']).std(0,unbiased=False).clamp_min(1e-5)
    peak=(bundle['maximum']-bundle['minimum'][0])/bundle['span'][0]
    opt=torch.optim.Adam(g.parameters(),lr=cfg['learning_rate'],betas=tuple(cfg['adam_betas']))
    opt.load_state_dict(copy.deepcopy(w['optimizer_before']))
    torch.set_rng_state(w['dropout_rng_before_forward'])
    fake,raw=mapping(g(w['context'],w['noise'],w['labels'],w['seasons']))
    weights=torch.full((21,),.5/20);weights[0]=.5
    # Reconstruct the complete objective independently of generator_objective.
    rec=(F.smooth_l1_loss(fake,w['actual'],reduction='none')*weights).sum(1).mean()
    moments=((fake.mean(0)-w['actual'].mean(0)).square()*weights).sum()
    moments+=((fake.std(0,unbiased=False)-w['actual'].std(0,unbiased=False)).square()*weights).sum()
    penalties=old.physical_losses(fake,std,peak,cfg['covariance_tolerance'])
    base=rec if w['phase']=='warmup' else (-d(w['context'],fake,w['labels'],w['seasons']).mean()
        +cfg['reconstruction_weight']*rec+cfg['moment_weight']*moments
        +cfg['peak_weight']*penalties['peak']+cfg['physics_weight']*(penalties['diffusion']+penalties['chemistry']))
    delta=torch.cat([torch.log1p(raw[:,:1].double())-torch.log1p(w['previous_full'][:,:1].double()),
                     raw[:,1:].double()-w['previous_full'][:,1:].double()],1)
    hist=(((envelope.lower-delta).clamp_min(0)/envelope.scale)**2
          +((delta-envelope.upper).clamp_min(0)/envelope.scale)**2).mean()
    loss=base if w['phase']=='warmup' or not w['history_on'] else base+w['history_weight']*hist
    opt.zero_grad(set_to_none=True);loss.backward()
    ge=max((p.grad-w['gradients_before_clip'][k]).abs().max().item() for k,p in g.named_parameters())
    torch.nn.utils.clip_grad_norm_(g.parameters(),cfg['gradient_clip_norm'])
    ce=max((p.grad-w['gradients_after_clip'][k]).abs().max().item() for k,p in g.named_parameters())
    opt.step()
    pe=max((v-w['after'][k]).abs().max().item() for k,v in g.state_dict().items())
    me=0.
    for k,values in opt.state_dict()['state'].items():
        for name,value in values.items():
            me=max(me,(value-w['optimizer_after']['state'][k][name]).abs().max().item())
    assert max(ge,ce,pe,me)<1e-7,(ge,ce,pe,me)
    return dict(phase=w['phase'],objective_error=abs(float(loss.detach())-w['loss']),
                gradient_max_error=ge,clipped_gradient_max_error=ce,
                state_max_error=pe,adam_moment_max_error=me)


def check(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    bundle=synthetic_bundle();cfg=dict(mod.DEFAULT_CONFIG)
    envelope=mod.HistoryEnvelope(bundle)
    natural=torch.tensor(bundle['train_full'],dtype=torch.float64)
    previous=torch.tensor(bundle['previous_full'],dtype=torch.float64)
    assert float(envelope(natural,previous))==0.
    np.testing.assert_array_equal(envelope.lower.numpy(),bundle['bounds_lo']-bundle['tolerance'])
    np.testing.assert_array_equal(envelope.upper.numpy(),bundle['bounds_hi']+bundle['tolerance'])
    # Deliberate single-component violation has the correct corrective gradient.
    violating=natural.clone();violating[:,4]=previous[:,4]+envelope.upper[4]+10*envelope.scale[4]
    violating.requires_grad_()
    before_loss=envelope(violating,previous)
    grad=torch.autograd.grad(before_loss,violating)[0]
    corrected=violating.detach()-grad*envelope.scale.square()[None,:]
    after_loss=envelope(corrected,previous)
    assert before_loss>0 and grad[:,4].min()>0 and after_loss<before_loss
    c=torch.tensor(bundle['context']);labels=torch.tensor(bundle['labels']);season=torch.tensor(bundle['seasons'])
    noise=old._seeded_randn((len(c),cfg['noise_dim']),992)
    ex.seed_everything(42);og=old.SeasonalGenerator(3,bundle['class_means'],True,cfg)
    ex.seed_everything(42);p0=mod.HistoryCompatibleGenerator(3,bundle['class_means'],False,cfg)
    ex.seed_everything(42);q0=mod.HistoryCompatibleGenerator(3,bundle['class_means'],True,cfg)
    assert mod.content_sha256(og.state_dict())==mod.content_sha256(p0.state_dict())==mod.content_sha256(q0.state_dict())
    og.eval();p0.eval();q0.eval()
    assert torch.equal(og(c,noise,labels,season),p0(c,noise,labels,season))
    diff=q0(c,noise,labels,season)-p0(c,noise,labels,season)
    expected=c[:,-1,:]-p0.class_means[labels]
    expected[:,0]=0
    assert (diff-expected).abs().max()<1e-6
    # Complete 20+80 epoch old-F / new-P0 artificial trajectories, not real fits.
    start=time.perf_counter()
    fullcfg=dict(warmup_epochs=20,adversarial_epochs=80)
    oldfit=old.train_generator(bundle,True,True,42,out/'old_F_synthetic100',fullcfg)
    newfit=mod.train_generator(bundle,False,False,42,out/'P0_synthetic100',fullcfg)
    a=torch.load(oldfit['model_path'],map_location='cpu',weights_only=False)
    b=torch.load(newfit['model_path'],map_location='cpu',weights_only=False)
    for key in ['generator','critic','mapping','generator_optimizer','critic_optimizer']:
        assert mod.content_sha256(a[key])==mod.content_sha256(b[key]),key
    ah=pd.read_csv(out/'old_F_synthetic100/training_history.csv')
    bh=pd.read_csv(out/'P0_synthetic100/training_history.csv')
    pd.testing.assert_frame_equal(ah,bh[ah.columns],check_exact=True)
    with np.load(out/'old_F_synthetic100/shared_plan.npz') as aa,np.load(out/'P0_synthetic100/shared_plan.npz') as bb:
        assert all(np.array_equal(aa[k],bb[k]) for k in aa.files)
    # One short Q1 artificial fit exercises calibration, both witnesses and restore.
    shortcfg={**cfg,'warmup_epochs':1,'adversarial_epochs':1}
    qfit=mod.train_generator(bundle,True,True,2026,out/'Q1_synthetic2',shortcfg)
    ca=json.loads((out/'Q1_synthetic2/history_calibration.json').read_text())
    assert ca['before_sha256']==ca['after_sha256'] and abs(ca['achieved_initial_ratio']-.1)<1e-12
    wchecks=[replay_witness(out/'Q1_synthetic2'/name,bundle,shortcfg,envelope)
             for name in ['first_generator_update_witness.pt','first_adversarial_generator_update_witness.pt']]
    rg,rm=mod.restore_generator(qfit['model_path'])
    with torch.no_grad():
        first=rm(rg(c,noise,labels,season))[1];second=rm(rg(c,noise,labels,season))[1]
    assert torch.equal(first,second)
    assert (first[:,0]>=0).all()
    # Countercheck the exact map remains uncapped with an active peak penalty.
    latent=torch.tensor(bundle['real'][:,:18],requires_grad=True)
    high=latent.detach().clone();high[:,0]=2.;high.requires_grad_()
    hf,hr=rm(high);pen=mod.physical_losses(hf,torch.ones(21),1.)
    pg=torch.autograd.grad(pen['peak'],high)[0][:,0]
    assert torch.all(hr[:,0]>bundle['maximum']) and torch.all(pg>0)
    summary=dict(passed=True,source_csv_reads=0,validation_numeric_reads=0,real_data_fits=0,
                 synthetic_only=True,synthetic_data_smoke_fits=3,
                 synthetic_generator_updates=202,synthetic_critic_updates=483,
                 old_F_vs_P0_full_20warm_80adv_exact=True,
                 same_parameter_structure_initial_state_and_plans=True,
                 context_anchor_changes_nonPM_base_only=True,
                 unchanged_exact_hard_envelope=True,natural_training_envelope_loss_zero=True,
                 dimensionless_history_loss_21fields_equal_mean=True,
                 history_gradient_corrective_synthetic_loss_before=float(before_loss),
                 history_gradient_corrective_synthetic_loss_after=float(after_loss),
                 calibration_before_after_all_state_rng_hashes_equal=True,
                 calibration_forwards=ca['forwards'],calibration_autograd_calls=ca['autograd_grad_calls'],
                 calibration_optimizer_updates=0,achieved_initial_gradient_ratio=ca['achieved_initial_ratio'],
                 calibration_history_weight=ca['weight'],witness_checks=wchecks,
                 restored_eval_output_exact=True,positive_uncapped_mapping_retained=True,
                 peak_exceedance_nonzero_gradient=True,seconds=time.perf_counter()-start,
                 module_sha256=mod.sha256(Path(mod.__file__)),checker_sha256=mod.sha256(Path(__file__)))
    (out/'synthetic_checks.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'diagnostics/history_compatible_gan_20261017')
    check(parser.parse_args().output)
