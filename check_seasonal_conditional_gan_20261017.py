"""Meaningful synthetic-only checks; no source CSV or validation reads."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import time
import copy
import run_experiment as ex
import full_environment_gan as joint
import numpy as np
import torch
from torch.nn import functional as F
import seasonal_conditional_gan_20261017 as mod


def check(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rng = np.random.default_rng(812)
    n = 256
    raw = rng.normal(0, 2, (n,18))
    for name, low, high in [("PM25",5,200),("MDA8",10,180),("NO2",5,90),("BLH",50,2200),
                             ("RH",10,100),("SLP",97000,103000),("SSR",0,2e7),("T2m",260,310),
                             ("TCC",0,1),("TP",0,.02)]:
        raw[:,joint.PRIMITIVES.index(name)] = rng.uniform(low,high,n)
    pos = {k:i for i,k in enumerate(joint.PRIMITIVES)}
    ws = np.hypot(raw[:,pos['U10']],raw[:,pos['V10']])
    full = np.column_stack([raw,ws,ws*raw[:,pos['BLH']],raw[:,pos['NO2']]+raw[:,pos['MDA8']]])
    minimum = full.min(0); span = np.maximum(np.ptp(full,axis=0),1e-5)
    real = (full-minimum)/span
    labels = np.arange(n)%3
    seasons = np.eye(2,dtype=np.float32)[np.arange(n)%2]
    class_means = np.stack([real[labels==i,:18].mean(0) for i in range(3)])
    context = rng.uniform(0,1,(n,7,18)).astype(np.float32)
    bundle = dict(context=context,real=real.astype(np.float32),labels=labels,seasons=seasons,
                  minimum=minimum,span=span,maximum=float(full[:,0].max()),
                  class_means=class_means,primitive_names=joint.PRIMITIVES,full_names=joint.FULL_NAMES,
                  metadata={'synthetic_only':True,'source_csv_reads':0})
    cfg=dict(mod.DEFAULT_CONFIG)
    ex.seed_everything(42)
    goff=mod.SeasonalGenerator(3,class_means,False,cfg)
    doff=mod.SeasonalCritic(3,False,cfg)
    ex.seed_everything(42)
    gon=mod.SeasonalGenerator(3,class_means,True,cfg)
    don=mod.SeasonalCritic(3,True,cfg)
    assert all(torch.equal(v,gon.state_dict()[k]) for k,v in goff.state_dict().items())
    assert all(torch.equal(v,don.state_dict()[k]) for k,v in doff.state_dict().items())
    c=torch.tensor(context); l=torch.tensor(labels); s=torch.tensor(seasons); noise=torch.randn(n,8)
    goff.eval();gon.eval()
    offa=goff(c,noise,l,s);offb=goff(c,noise,l,s.flip(1))
    assert torch.equal(offa,offb)
    ona=gon(c,noise,l,s);onb=gon(c,noise,l,s.flip(1))
    assert not torch.equal(ona,onb)
    assert torch.equal(doff(c,torch.tensor(real,dtype=torch.float32),l,s),
                       doff(c,torch.tensor(real,dtype=torch.float32),l,s.flip(1)))
    assert not torch.equal(don(c,torch.tensor(real,dtype=torch.float32),l,s),
                           don(c,torch.tensor(real,dtype=torch.float32),l,s.flip(1)))
    mapping=mod.SmoothPhysicalMap(joint.PRIMITIVES,joint.FULL_NAMES,minimum,span)
    latent=torch.tensor(real[:,:18],dtype=torch.float32,requires_grad=True)
    scaled,mapped=mapping(latent)
    identity_ws=(mapped[:,18]-torch.sqrt(mapped[:,pos['U10']].square()+mapped[:,pos['V10']].square()+1e-12)).abs().max().item()
    identity_di=(mapped[:,19]-mapped[:,pos['BLH']]*mapped[:,18]).abs().max().item()
    identity_ri=(mapped[:,20]-(mapped[:,pos['NO2']]+mapped[:,pos['MDA8']])).abs().max().item()
    assert max(identity_ws,identity_di,identity_ri)==0
    assert all((mapped[:,i]>=0).all() for i,k in enumerate(joint.PRIMITIVES) if k in mapping.nonnegative)
    assert ((mapped[:,pos['RH']]>=0)&(mapped[:,pos['RH']]<=100)).all()
    assert ((mapped[:,pos['TCC']]>=0)&(mapped[:,pos['TCC']]<=1)).all()
    # Uncapped PM projection and nonzero soft-peak gradient above own training max.
    high=latent.detach().clone();high[:,0]=2.;high.requires_grad_()
    hf,hr=mapping(high)
    std=torch.tensor(real,dtype=torch.float32).std(0,unbiased=False).clamp_min(1e-5)
    pp=mod.physical_losses(hf,std,1.)
    pg=torch.autograd.grad(pp['peak'],high)[0][:,0]
    assert hr[:,0].min()>full[:,0].max() and pp['peak']>0 and torch.all(pg>0)
    # Synthetic sign violations must activate both covariance hinges and gradients.
    violation=torch.zeros((32,21),dtype=torch.float32)
    violation[:,0]=torch.linspace(0,1,32);violation[:,19]=violation[:,0];violation[:,20]=-violation[:,0]
    violation.requires_grad_()
    vp=mod.physical_losses(violation,torch.ones(21),1.)
    vg=torch.autograd.grad(vp['diffusion']+vp['chemistry'],violation)[0]
    assert vp['diffusion']>0 and vp['chemistry']>0 and torch.isfinite(vg).all() and vg.abs().sum()>0
    # Exactly identical plans and partitioned natural empirical orders.
    plan1=mod.make_plan(n,42,cfg);plan2=mod.make_plan(n,42,cfg)
    assert all(np.array_equal(plan1[k],plan2[k]) for k in plan1)
    assert all(np.array_equal(np.sort(row),np.arange(n)) for row in plan1['epoch_permutations'])
    # One warmup plus one adversarial epoch on explicitly artificial data.
    tinycfg=dict(warmup_epochs=1,adversarial_epochs=1)
    started=time.perf_counter()
    result=mod.train_generator(bundle,True,True,42,out/'synthetic_fit',tinycfg)
    elapsed=time.perf_counter()-started
    rg,rm=mod.restore_generator(result['model_path'])
    with torch.no_grad():
        first,_=rm(rg(c,noise,l,s));second,_=rm(rg(c,noise,l,s))
    assert torch.equal(first,second)
    # Reconstruct saved warmup AND first adversarial forward, full gradients,
    # clipping, Adam moments and parameter update without any fitting loop.
    witness_checks=[]
    for filename in ['first_generator_update_witness.pt','first_adversarial_generator_update_witness.pt']:
        w=torch.load(out/'synthetic_fit'/filename,map_location='cpu',weights_only=False)
        cg=mod.SeasonalGenerator(3,class_means,True,{**cfg,**tinycfg});cg.load_state_dict(w['before']);cg.train()
        cd=mod.SeasonalCritic(3,True,cfg);cd.load_state_dict(w['critic_before_generator'])
        for p in cd.parameters():p.requires_grad_(False)
        optimizer=torch.optim.Adam(cg.parameters(),lr=cfg['learning_rate'],betas=tuple(cfg['adam_betas']))
        optimizer.load_state_dict(copy.deepcopy(w['optimizer_before']))
        torch.set_rng_state(w['dropout_rng_before_forward'])
        ff,_=mapping(cg(w['context'],w['noise'],w['labels'],w['seasons']))
        weights=torch.full((21,),.5/20);weights[0]=.5
        rec=(F.smooth_l1_loss(ff,w['actual'],reduction='none')*weights).sum(1).mean()
        moments=((ff.mean(0)-w['actual'].mean(0)).square()*weights).sum()+((ff.std(0,unbiased=False)-w['actual'].std(0,unbiased=False)).square()*weights).sum()
        penalties=mod.physical_losses(ff,std,1.,cfg['covariance_tolerance'])
        loss=rec if w['phase']=='warmup' else -cd(w['context'],ff,w['labels'],w['seasons']).mean()+2*rec+5*moments+.2*penalties['peak']+.2*(penalties['diffusion']+penalties['chemistry'])
        optimizer.zero_grad(set_to_none=True);loss.backward()
        grad_error=max((p.grad-w['gradients_before_clip'][k]).abs().max().item() for k,p in cg.named_parameters())
        torch.nn.utils.clip_grad_norm_(cg.parameters(),10.)
        clipped_error=max((p.grad-w['gradients_after_clip'][k]).abs().max().item() for k,p in cg.named_parameters())
        optimizer.step()
        state_error=max((v-w['after'][k]).abs().max().item() for k,v in cg.state_dict().items())
        moment_error=0.
        actual_state=optimizer.state_dict()
        for key,values in actual_state['state'].items():
            for name,value in values.items():
                moment_error=max(moment_error,(value-w['optimizer_after']['state'][key][name]).abs().max().item())
        assert max(grad_error,clipped_error,state_error,moment_error)<1e-7
        witness_checks.append(dict(phase=w['phase'],gradient_max_error=grad_error,clipped_gradient_max_error=clipped_error,
                                   parameter_update_max_error=state_error,adam_moment_max_error=moment_error))
    summary=dict(passed=True,source_csv_reads=0,validation_reads=0,real_data_fits=0,
                 synthetic_data_smoke_fits=1,synthetic_generator_updates=2,synthetic_critic_updates=3,
                 identities_max_error=dict(WS=identity_ws,DI=identity_di,RI_proxy=identity_ri),
                 common_initial_generator_exact=True,common_initial_critic_exact=True,
                 season_off_mask_exact=True,season_on_changes_generator_and_critic=True,
                 same_seed_plan_exact=True,each_epoch_natural_permutation=True,
                 uncapped_PM_and_active_softpeak_gradient=True,
                 both_sign_violations_have_nonzero_gradient=True,restored_eval_output_exact=True,
                 witness_checks=witness_checks,benchmark_synthetic_seconds=elapsed,
                 projection_beta=20.,training_rows_synthetic=n,
                 approximate_single_GAN_seconds_no_IOadjustment=elapsed*9*50,
                 module_sha256=mod.sha256(Path(mod.__file__)),checker_sha256=mod.sha256(Path(__file__)))
    (out/'synthetic_checks.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'diagnostics/seasonal_conditional_gan_20261017')
    args=p.parse_args();check(args.output)
