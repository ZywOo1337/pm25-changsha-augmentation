"""Independent zero-fit audit of the history-compatible 2 x 2 inner pilot.

Only frozen own-prefix/inner-validation artifacts are opened. No source table,
AP fit, full-network fit or optimizer update is performed. The preceding audit's
NumPy math helpers are reused; the training runner is never imported.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random

import audit_seasonal_pilot_20261017 as base  # sklearn before torch
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/history_compatible_hybrid_20261017'
PREVIOUS = ROOT/'outputs/seasonal_hybrid_pilot_20261017'
REVIEW = ROOT/'diagnostics/history_hybrid_review_20261017'
SEEDS = (42, 2026, 3407)
ARMS = ('P0', 'P1', 'Q0', 'Q1')
NEW_ARMS = ('P1', 'Q0', 'Q1')
SOURCES = {}
sha, close, tn = base.sha, base.close, base.tensor_numpy


def track(path):
    path=Path(path).resolve(); digest=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==digest, path
    SOURCES[str(path)]=digest
    return path


def js(path): return json.loads(track(path).read_text(encoding='utf-8'))
def csv(path): return pd.read_csv(track(path),float_precision='round_trip')
def cp(path): return torch.load(track(path),map_location='cpu',weights_only=False)
def bank(path):
    with np.load(track(path),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    assert not path.exists(), f'Never overwrite audit artifact: {path}'
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def audit_prepared():
    p=js(OUT/'protocol_before_training.json')['protocol']
    assert p['version']=='history_compatible_hybrid_inner_v1'
    assert p['seeds']==list(SEEDS) and p['arms']==list(ARMS) and p['new_GAN_arms']==list(NEW_ARMS)
    assert p['planned_new_GAN_fits']==p['planned_maximum_new_MLP_fits']==9
    assert p['factors']=={'P0':[False,False],'P1':[False,True],'Q0':[True,False],'Q1':[True,True]}
    assert p['fit_end']=='2021-02-21' and p['validation']==['2021-03-01','2022-02-28']
    assert p['gap_days']==7 and p['season_on'] and p['physics_on']
    assert p['GAN']['history_gradient_ratio']==.1 and p['GAN']['history_std_floor']==1e-5
    assert p['primary_candidate']=='Q1' and p['no_automatic_adoption'] and p['no_automatic_outer_launch']
    assert p['numeric_scope']=={'GAN_max':'2021-02-21','evaluation_max':'2022-02-28','outer_rows':0}
    assert p['prior_protocol_sha256']==sha(track(PREVIOUS/'protocol_before_training.json'))
    old=js(PREVIOUS/'protocol_before_training.json')['protocol']
    for k,v in old['GAN'].items(): assert p['GAN'][k]==v,(k,p['GAN'][k],v)
    copied=['training_arrays.npz','training_reference.json','split.json','validation_arrays.npz',
        'gan_training_bundle.npz','gan_metadata.json','AP_bridge.json','AP_patent_reference.json',
        'cluster_centers.csv','eligible_training_clusters.csv']
    for name in copied: assert sha(track(OUT/name))==sha(track(PREVIOUS/name)),name
    for seed in SEEDS:
        for name in ['predictor_initial.pt','training_plan.npz','candidate_plan.npz']:
            assert sha(track(OUT/f'shared/seed_{seed}'/name))==sha(track(PREVIOUS/f'shared/seed_{seed}'/name))
    a,b,v=bank(OUT/'training_arrays.npz'),bank(OUT/'gan_training_bundle.npz'),bank(OUT/'validation_arrays.npz')
    meta,info=js(OUT/'gan_metadata.json'),js(OUT/'AP_bridge.json')
    assert len(a['y_raw'])==2178 and b['context'].shape==(2178,7,18) and b['real'].shape==(2178,21)
    assert max(a['dates'])=='2021-02-21' and min(v['dates'])=='2021-03-01' and max(v['dates'])=='2022-02-28'
    assert len(v['dates'])==365 and meta['maximum_context_date']=='2021-02-20'
    delta=b['train_full']-b['previous_full']
    delta[:,0]=np.log1p(b['train_full'][:,0])-np.log1p(b['previous_full'][:,0])
    close(b['bounds_lo'],delta.min(0),0,0);close(b['bounds_hi'],delta.max(0),0,0)
    close(b['tolerance'],1e-6*np.maximum.reduce([abs(delta.min(0)),abs(delta.max(0)),np.ptp(delta,axis=0),np.ones(21)]),0,0)
    assert np.isfinite(delta).all() and b['quotas'].sum()==109
    hashes=js(OUT/'prepared_source_hashes.json')
    for name,digest in hashes.items():assert sha(track(name))==digest,name
    # Reuse the fully independent, preceding data/AP audit receipt by exact input
    # identity; do not parse the source CSV or re-fit AP again in this study.
    previous=js(ROOT/'diagnostics/seasonal_pilot_review_20261017/prepared_audit.json')
    assert previous['passed'] and previous['all_raw_features_histories_and_plans_exact']
    return dict(passed=True,byte_identical_frozen_data_and_plans=True,
        reused_previous_independent_prefix_and_AP_verification=True,source_csv_numeric_reads=0,
        new_network_fits=0,new_AP_fits=0,optimizer_steps=0,maximum_GAN_numeric_date='2021-02-21',
        maximum_evaluation_numeric_date='2022-02-28',history_bounds_reconstructed_exactly=True,
        same_nine_GAN_runs_planned=True),a,b,v,meta,info


def numpy_generator(context,noise,labels,seasons,state,anchor,dropout=.1,dropout_seed=None):
    s={k:tn(v) for k,v in state.items()};context=np.asarray(context,np.float32)
    labels=np.asarray(labels,int);noise=np.asarray(noise,np.float32);seasons=np.asarray(seasons,np.float32)
    width=s['lstm.weight_hh_l0'].shape[1];h=np.zeros((len(context),width),np.float32);c=np.zeros_like(h)
    for t in range(context.shape[1]):
        gate=(context[:,t]@s['lstm.weight_ih_l0'].T+s['lstm.bias_ih_l0']
            +h@s['lstm.weight_hh_l0'].T+s['lstm.bias_hh_l0'])
        i,f,g,o=np.split(gate,4,axis=1)
        i,f,o=[1/(1+np.exp(-z)) for z in (i,f,o)]
        c=f*c+i*np.tanh(g);h=o*np.tanh(c)
    z=np.concatenate([h,noise,s['embedding.weight'][labels],seasons],axis=1)
    hidden=np.maximum(z@s['output.0.weight'].T+s['output.0.bias'],0)
    if dropout_seed is not None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(dropout_seed))
            mask=F.dropout(torch.ones(hidden.shape,dtype=torch.float32),p=dropout,training=True).numpy()
        hidden*=mask
    residual_base=s['class_means'][labels]
    if anchor: residual_base=np.concatenate([residual_base[:,:1],context[:,-1,1:]],axis=1)
    return residual_base+hidden@s['output.3.weight'].T+s['output.3.bias']


def envelope_values(bundle):
    delta=bundle['train_full'].astype(float)-bundle['previous_full'].astype(float)
    delta[:,0]=np.log1p(bundle['train_full'][:,0])-np.log1p(bundle['previous_full'][:,0])
    return bundle['bounds_lo']-bundle['tolerance'],bundle['bounds_hi']+bundle['tolerance'],np.maximum(delta.std(0),1e-5)


def numpy_history(raw,previous,bundle):
    raw,previous=np.asarray(raw,float),np.asarray(previous,float)
    delta=raw-previous;delta[:,0]=np.log1p(raw[:,0])-np.log1p(previous[:,0])
    lower,upper,scale=envelope_values(bundle)
    return float(np.mean((np.maximum(lower-delta,0)/scale)**2+(np.maximum(delta-upper,0)/scale)**2))


def content_hash(value):
    h=hashlib.sha256()
    def put(x):
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous().numpy();h.update(b'tensor'+str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
        elif isinstance(x,np.ndarray):
            a=np.ascontiguousarray(x);h.update(b'ndarray'+str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
        elif isinstance(x,dict):
            h.update(b'dict')
            for k in sorted(x,key=lambda v:(type(v).__name__,str(v))):put(k);put(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(type(x).__name__.encode())
            for item in x:put(item)
        else:h.update((type(x).__name__+':'+repr(x)).encode())
    put(value);return h.hexdigest()


def torch_losses(g,d,mapping,w,bundle,cfg,history_weight=0.):
    """Independent scalar formulas on library autograd, never optimizer.step."""
    torch.manual_seed(int(w['dropout_seed']))
    primitive=g(w['context'],w['noise'],w['labels'],w['seasons']);fake,raw=mapping(primitive)
    weights=torch.full((21,),.5/20,dtype=torch.float32);weights[0]=.5
    actual=w['actual'];rec=(F.smooth_l1_loss(fake,actual,reduction='none')*weights).sum(1).mean()
    moment=((fake.mean(0)-actual.mean(0)).square()*weights).sum()+((fake.std(0,unbiased=False)-actual.std(0,unbiased=False)).square()*weights).sum()
    sd=torch.tensor(bundle['real']).std(0,unbiased=False).clamp_min(1e-5)
    y=fake[:,0]
    def cov(j):return ((y-y.mean())*(fake[:,j]-fake[:,j].mean())).mean()/(sd[0]*sd[j])
    physics=cfg['physics_weight']*(F.relu(cov(19)-cfg['covariance_tolerance'])+F.relu(-cov(20)-cfg['covariance_tolerance']))
    cap=(float(bundle['train_full'][:,0].max())-float(mapping.full_minimum[0]))/float(mapping.full_span[0])
    peak=F.relu(y-cap).square().mean()
    adv=-d(w['context'],fake,w['labels'],w['seasons']).mean()
    base_loss=rec if w.get('phase')=='warmup' else adv+cfg['reconstruction_weight']*rec+cfg['moment_weight']*moment+cfg['peak_weight']*peak+physics
    previous=w['previous_full'].double();delta=torch.cat([torch.log1p(raw[:,:1].double())-torch.log1p(previous[:,:1]),raw[:,1:].double()-previous[:,1:]],axis=1)
    lower,upper,scale=[torch.tensor(a,dtype=torch.float64) for a in envelope_values(bundle)]
    hist=((F.relu(lower-delta)/scale)**2+(F.relu(delta-upper)/scale)**2).mean()
    total=base_loss+history_weight*hist if w.get('phase')!='warmup' else base_loss
    return total,base_loss,hist


def architecture(bundle,cfg,anchor):
    import history_compatible_gan_20261017 as module
    g=module.HistoryCompatibleGenerator(len(bundle['class_means']),bundle['class_means'],anchor,cfg)
    d=module.SeasonalCritic(len(bundle['class_means']),True,cfg)
    meta=js(OUT/'gan_metadata.json')
    mapping=module.SmoothPhysicalMap(meta['primitive_names'],meta['full_names'],bundle['minimum'],bundle['span'],cfg['positive_beta'])
    g.train();d.train()
    return g,d,mapping


def audit_calibration(folder,bundle,cfg,anchor,on):
    saved=js(folder/'history_calibration.json')
    if not on:
        assert not saved['enabled'] and saved['weight']==saved['forwards']==saved['autograd_grad_calls']==saved['optimizer_updates']==0
        assert not (folder/'history_calibration_state.pt').exists()
        return dict(enabled=False,weight=0.,passed=True)
    assert saved['enabled']
    if saved['passed']:
        assert saved['optimizer_updates']==0
        assert saved['n_batches']==9 and saved['n_rows']==2178 and saved['forwards']==9 and saved['autograd_grad_calls']==18
        assert saved['reference_epoch']==21 and saved['target_ratio']==.1 and saved['only_initial_ratio'] and saved['weight_frozen_after_calibration']
    assert saved['before_sha256']==saved['after_sha256']
    snap=cp(folder/'history_calibration_state.pt')
    for k,v in snap.items():assert content_hash(v)==saved['before_sha256'][k],k
    g,d,mapping=architecture(bundle,cfg,anchor);g.load_state_dict(snap['generator']);d.load_state_dict(snap['critic'])
    rows=csv(folder/'history_calibration_batches.csv');plan=bank(folder/'shared_plan.npz')
    assert len(rows)==9
    maximum=0.;base_norm=[];hist_norm=[]
    with torch.random.fork_rng(devices=[]):
        for ib,begin in enumerate(range(0,2178,256)):
            ids=plan['epoch_permutations'][20,begin:begin+256]
            ns,ds=plan['noise_dropout_seeds'][20,ib,3]
            trng=torch.Generator(device='cpu').manual_seed(int(ns))
            w={k:torch.tensor(bundle[v][ids]) for k,v in [('context','context'),('actual','real'),('labels','labels'),('seasons','seasons'),('previous_full','previous_full')]}
            w.update(noise=torch.randn((len(ids),8),generator=trng),dropout_seed=int(ds),phase='adversarial')
            _,base_loss,hist=torch_losses(g,d,mapping,w,bundle,cfg)
            bg=torch.autograd.grad(base_loss,tuple(g.parameters()),retain_graph=True)
            hg=torch.autograd.grad(hist,tuple(g.parameters()))
            bn=math.sqrt(sum(float(a.double().square().sum()) for a in bg));hn=math.sqrt(sum(float(a.double().square().sum()) for a in hg))
            base_norm.append(bn);hist_norm.append(hn)
            r=rows.iloc[ib];assert r.batch==ib and r.n_rows==len(ids) and r.noise_seed==ns and r.dropout_seed==ds
            for k,v in [('base_loss',float(base_loss.detach())),('history_loss',float(hist.detach())),('base_gradient_l2',bn),('history_gradient_l2',hn)]:
                maximum=max(maximum,close(r[k],v,1e-7,2e-6))
    gb=math.sqrt(np.mean(np.square(base_norm)));gh=math.sqrt(np.mean(np.square(hist_norm)))
    values=[('base_gradient_rms',gb),('history_gradient_rms',gh)]
    if saved['passed']:
        values.extend([('weight',.1*gb/gh),('achieved_initial_ratio',.1)])
    else:
        assert saved['history_gradient_rms']<=cfg['history_gradient_floor'] or not np.isfinite(saved['history_gradient_rms'])
        assert 'weight' not in saved and not (folder/'model.pt').exists()
    for k,v in values:maximum=max(maximum,close(saved[k],v,1e-7,2e-6))
    if not saved['passed']:
        return dict(enabled=True,passed=False,expected_predeclared_failure=True,
            base_gradient_rms=gb,history_gradient_rms=gh,calibration_batches=9,
            zero_optimizer_updates=True,saved_pre_post_all_state_and_rng_hashes_identical=True,
            independent_autograd_replay_max_abs_error=maximum)
    return dict(enabled=True,weight=saved['weight'],passed=True,calibration_batches=9,zero_optimizer_updates=True,
        saved_pre_post_all_state_and_rng_hashes_identical=True,independent_autograd_replay_max_abs_error=maximum,
        independent_symbolic_GAN_backprop=False)


def audit_failed_gan(folder,bundle,arm,seed):
    """A predeclared calibration failure is retained as a partial real fit."""
    failure=js(folder/'failure.json');ref=js(folder/'training_reference.json');cfg=ref['config']
    assert failure['status']=='failed' and failure['actual_new_fits']==1 and arm.endswith('1')
    assert 'History gradient calibration failed' in failure['error']
    initial=cp(folder/'initial_state.pt');old=cp(PREVIOUS/f'gan/seed_{seed}/arm_F/initial_state.pt')
    base.states_equal(initial['generator'],old['generator']);base.states_equal(initial['critic'],old['critic'])
    plan=bank(folder/'shared_plan.npz');oldplan=bank(PREVIOUS/f'gan/seed_{seed}/arm_F/shared_plan.npz')
    for k in plan:close(plan[k],oldplan[k],0,0)
    calibration=audit_calibration(folder,bundle,cfg,arm.startswith('Q'),True)
    assert not calibration['passed'] and calibration['expected_predeclared_failure']
    h=csv(folder/'training_history.csv');assert len(h)==20 and h.phase.eq('warmup').all() and h.n_rows.eq(2178).all()
    close(h.generator_total,h.reconstruction,1e-7,1e-6)
    snap=cp(folder/'history_calibration_state.pt')
    assert all(int(float(state['step']))==180 for state in snap['generator_optimizer']['state'].values())
    assert not snap['critic_optimizer']['state']
    assert not (folder/'model.pt').exists() and not (folder/'fit_audit.json').exists()
    assert not (folder/'first_adversarial_generator_update_witness.pt').exists()
    first=cp(folder/'first_generator_update_witness.pt');base.states_equal(first['before'],initial['generator'])
    return dict(seed=seed,arm=arm,passed=True,status='expected_calibration_failure',
        completed_warmup_epochs=20,generator_updates=180,critic_updates=0,
        no_final_checkpoint=True,calibration=calibration)


def audit_gan(folder,bundle,arm,seed):
    ref=js(folder/'training_reference.json');fit=js(folder/'fit_audit.json');cfg=ref['config']
    anchor,on=arm.startswith('Q'),arm.endswith('1')
    assert ref['season_on'] and ref['physics_on'] and ref['context_anchor']==anchor and ref['history_on']==on
    assert fit['completed'] and fit['actual_generator_fits']==1 and fit['generator_updates']==900 and fit['critic_updates']==2160
    assert fit['validation_rows_seen']==fit['source_csv_reads']==fit['history_calibration_optimizer_updates']==0
    assert fit['n_train_rows']==2178 and fit['parameter_count_generator']==28258 and fit['parameter_count_critic']==17317
    assert cfg['warmup_epochs']==20 and cfg['adversarial_epochs']==80 and cfg['history_gradient_ratio']==.1
    assert cfg['history_gradient_floor']==1e-12 and cfg['history_std_floor']==1e-5
    lower,upper,scale=envelope_values(bundle)
    close(ref['history_lower'],lower,0,0);close(ref['history_upper'],upper,0,0);close(ref['history_scale_population_std'],scale,0,0)
    oldinitial=cp(PREVIOUS/f'gan/seed_{seed}/arm_F/initial_state.pt');initial=cp(folder/'initial_state.pt')
    base.states_equal(oldinitial['generator'],initial['generator']);base.states_equal(oldinitial['critic'],initial['critic'])
    plan=bank(folder/'shared_plan.npz');oldplan=bank(PREVIOUS/f'gan/seed_{seed}/arm_F/shared_plan.npz')
    for k in plan:close(plan[k],oldplan[k],0,0)
    for key,name in [('initial_state_sha256','initial_state.pt'),('shared_plan_sha256','shared_plan.npz'),('model_sha256','model.pt')]:
        assert fit[key]==sha(track(folder/name))
    calibration=audit_calibration(folder,bundle,cfg,anchor,on)
    saved=cp(folder/'model.pt');close(saved['history_weight'],calibration['weight'],0,0)
    for k,v in [('lower',lower),('upper',upper),('scale',scale)]:close(tn(saved['history_envelope'][k]),v,0,0)
    g,d,mapping=architecture(bundle,cfg,anchor)
    witnesses=[]
    for phase,epoch,file in [('warmup',1,'first_generator_update_witness.pt'),('adversarial',21,'first_adversarial_generator_update_witness.pt')]:
        w=cp(folder/file);assert w['phase']==phase and w['epoch']==epoch and w['batch']==0
        ids=plan['epoch_permutations'][epoch-1,:256];close(tn(w['ids']),ids,0,0)
        for k,v in [('context','context'),('actual','real'),('labels','labels'),('seasons','seasons'),('previous_full','previous_full')]:close(tn(w[k]),bundle[v][ids],0,0)
        ns,ds=plan['noise_dropout_seeds'][epoch-1,0,3];assert w['noise_seed']==ns and w['dropout_seed']==ds
        rng=torch.Generator(device='cpu').manual_seed(int(ns));close(tn(w['noise']),torch.randn((256,8),generator=rng).numpy(),0,0)
        if phase=='warmup':base.states_equal(initial['generator'],w['before'])
        primitive=numpy_generator(tn(w['context']),tn(w['noise']),tn(w['labels']),tn(w['seasons']),w['before'],anchor,cfg['dropout'],ds)
        fake,raw=base.gan_numpy_map(primitive,ref['minimum'],ref['span'],ref['primitive_names'],cfg['positive_beta'])
        score=base.gan_numpy_critic(tn(w['context']),fake,tn(w['labels']),tn(w['seasons']),w['critic_before_generator'],True)
        numerical=base.gan_numpy_losses(fake,tn(w['actual']),ref['train_std_population_clamped'],ref['peak_scaled'],ref['target_weights'],cfg,score,phase=='warmup',True)
        errors={}
        for k,v in numerical.items():
            actual=w['base_loss'] if k=='loss' else (w[k] if k in w else w['penalties'][k])
            errors[k]=close(actual,v,3e-6,3e-5)
        hist=numpy_history(raw,tn(w['previous_full']),bundle)
        errors['history_penalty']=close(w['history_penalty'],hist,1e-5,3e-5)
        full=numerical['loss']+(calibration['weight']*hist if on and phase=='adversarial' else 0.)
        errors['total']=close(w['loss'],full,3e-6,3e-5)
        # Replay gradients in the same autodiff framework with independent scalar
        # formulas, while the forward objective above is independently NumPy.
        g.load_state_dict(w['before']);d.load_state_dict(w['critic_before_generator'])
        with torch.random.fork_rng(devices=[]):
            total,bv,hv=torch_losses(g,d,mapping,w,bundle,cfg,calibration['weight'] if on else 0.)
            grads=torch.autograd.grad(total,tuple(g.parameters()))
        ge=0.
        for (name,_),grad in zip(g.named_parameters(),grads):ge=max(ge,close(tn(w['gradients_before_clip'][name]),tn(grad),1e-6,1e-5))
        errors['library_autograd_loss']=close(w['loss'],float(total.detach()),1e-8,1e-9)
        witnesses.append(dict(phase=phase,NumPy_objective_max_errors=errors,library_autograd_gradient_max_error=ge,**base.gan_optimizer_update_check(w,cfg)))
    h=csv(folder/'training_history.csv');assert len(h)==100 and h.n_rows.eq(2178).all() and h.n_batches.eq(9).all()
    close(h.epoch,np.arange(1,101),0,0)
    close(h.generator_total.iloc[:20],h.reconstruction.iloc[:20],1e-7,1e-6)
    btotal=h.adversarial+2*h.reconstruction+5*h.moments+.2*h.peak+.2*(h.diffusion+h.chemistry)
    close(h.base_total.iloc[20:],btotal.iloc[20:],2e-6,2e-5)
    close(h.generator_total.iloc[20:],h.base_total.iloc[20:]+calibration['weight']*h.history_penalty.iloc[20:],2e-6,2e-5)
    assert h.history_weight.iloc[:20].eq(0).all()
    close(h.history_weight.iloc[20:],np.full(80,calibration['weight']),0,0)
    return dict(seed=seed,arm=arm,passed=True,calibration=calibration,witnesses=witnesses)


def audit_generation(a,bundle,meta,info):
    centers=csv(OUT/'cluster_centers.csv');summary=csv(OUT/'generation_summary.csv');freeze=js(OUT/'all_generation_frozen.json')
    assert len(summary)==freeze['rows']==12 and not summary.duplicated(['seed','arm']).any()
    assert freeze['new_candidates']==62784 and freeze['reused_candidates']==20928 and freeze['all_candidates_before_new_predictor_validation']
    for path,digest in freeze['files'].items():assert sha(track(path))==digest,path
    checks=[]
    for seed in SEEDS:
        plan=bank(OUT/f'shared/seed_{seed}/candidate_plan.npz')
        repeated=np.repeat(plan['source_positions'],64);requested=np.repeat(plan['requested_AP'],64)
        for arm in ARMS:
            folder=OUT/f'generation/seed_{seed}/arm_{arm}';q=js(folder/'quality.json')
            if q.get('reason')=='GAN_training_failed':
                assert q['n_requested']==109 and q['n_accepted']==0 and not q['qualified'] and not q['quota_complete']
                assert not (folder/'candidate_audit.npz').exists() and not (folder/'accepted.npz').exists()
                checks.append(dict(seed=seed,arm=arm,n_accepted=0,qualified=False,candidates=0,
                    no_candidates_due_to_failed_GAN_fit=True));continue
            audit=bank(folder/'candidate_audit.npz');accepted=bank(folder/'accepted.npz')
            assert q['n_requested']==109 and q['maximum_source_context_date']=='2021-02-20' and q['no_DI_RI_sign_filter']
            assert audit['raw'].shape==(6976,21);close(audit['source_positions'],repeated,0,0)
            model=cp((PREVIOUS/f'gan/seed_{seed}/arm_F' if arm=='P0' else OUT/f'gan/seed_{seed}/arm_{arm}')/'model.pt')
            if arm=='P0':
                for name in ['candidate_audit.npz','accepted.npz','generated.csv']:
                    assert sha(track(folder/name))==sha(track(PREVIOUS/f'generation/seed_{seed}/arm_F'/name))
            numerical=[]
            for begin in range(0,len(repeated),256):
                ids=repeated[begin:begin+256];noise=plan['noise'].reshape(-1,8)[begin:begin+256]
                primitive=numpy_generator(bundle['context'][ids],noise,bundle['labels'][ids],bundle['seasons'][ids],model['generator'],arm.startswith('Q'))
                _,raw=base.gan_numpy_map(primitive,bundle['minimum'],bundle['span'],meta['primitive_names'],model['config']['positive_beta']);numerical.append(raw)
            error=close(audit['raw'],np.concatenate(numerical),.05,2e-5)
            masks=base.domain_and_acceptance(audit['raw'],repeated,requested,bundle,meta,info,centers)
            for k,v in masks.items():close(audit[k],v,0,0)
            matrix=masks['accepted'].reshape(109,64);chosen=np.where(matrix.any(1),matrix.argmax(1),-1);close(audit['chosen_trial'],chosen,0,0)
            valid=chosen>=0;indices=np.flatnonzero(valid)*64+chosen[valid]
            close(accepted['full_raw'],audit['raw'][indices],0,0);close(accepted['y_raw'],audit['raw'][indices,0],0,0)
            for k in ['source_positions','context_ids','requested_AP','source_high_run']:close(accepted[k],plan[k][valid],0,0)
            close(accepted['chosen_trial'],chosen[valid],0,0)
            close(accepted['X_raw'],np.concatenate([accepted['full_raw'][:,1:],a['X_raw'][accepted['source_positions'],-6:]],axis=1),0,0)
            assert q['qualified']==q['quota_complete']==bool(valid.all()) and q['n_accepted']==int(valid.sum())
            assert q['peak_rejections']==int((~masks['peak']).sum()) and q['AP_rejections']==int((~masks['AP']).sum()) and q['history_rejections']==int((~masks['history']).sum())
            sr=summary[(summary.seed==seed)&(summary.arm==arm)].iloc[0]
            for k in ['n_requested','n_accepted','quota_complete','qualified','candidates','peak_rejections','AP_rejections','history_rejections']:
                assert sr[k]==q[k],(seed,arm,k)
            checks.append(dict(seed=seed,arm=arm,n_accepted=int(valid.sum()),qualified=bool(valid.all()),candidates=6976,
                NumPy_float32_raw_max_abs_error=error,all_hard_masks_first_accept_indices_native_histories_exact=True))
    return checks


def audit_metrics(validation):
    t,e=csv(OUT/'validation_metrics.csv'),csv(OUT/'event_metrics.csv');assert not t.duplicated(['seed','arm','policy']).any()
    assert set(t.policy)=={'selected','fixed200'} and set('AB').issubset(set(t.arm))
    maximum=event_maximum=0.;total_events=0
    for _,r in t.iterrows():
        p=csv(r.prediction_path);pred=p.predicted_pm25.to_numpy(float);y=validation['y_raw'];lag=validation['observed_lag1']
        np.testing.assert_array_equal(p.date.astype(str),validation['dates']);close(p.observed_pm25,y,0,0);close(p.observed_lag1,lag,0,0)
        metrics=base.independent_metrics(y,lag,pred)
        for k,v in metrics.items():
            if k in t:maximum=max(maximum,close(r[k],v,1e-11,1e-12))
        err=pred-y
        extra=dict(n=len(y),mae=float(abs(err).mean()),r2=1-float((err**2).sum())/float(((y-y.mean())**2).sum()),false_alarm_count=int(((y<=75)&(pred>75)).sum()),missed_high_count=int(((y>75)&(pred<=75)).sum()),peak_observed=float(y.max()),peak_prediction=float(pred[int(y.argmax())]),maximum_prediction=float(pred.max()))
        for k,v in extra.items():maximum=max(maximum,close(r[k],v,1e-11,1e-12))
        assert r.peak_date==validation['dates'][int(y.argmax())] and r.maximum_prediction_date==validation['dates'][int(pred.argmax())]
        expected,stats=base.independent_event_metrics(validation['dates'],y,pred)
        for k,v in stats.items():maximum=max(maximum,close(r[k],np.nan if v is None else v,1e-11,1e-12))
        actual=e[(e.seed==r.seed)&(e.arm==r.arm)&(e.policy==r.policy)].sort_values('event_id')
        assert len(actual)==len(expected);total_events+=len(expected)
        for (_,ar),er in zip(actual.iterrows(),expected):
            for k,v in er.items():
                if v is None:assert pd.isna(ar[k])
                elif isinstance(v,str):assert ar[k]==v
                else:event_maximum=max(event_maximum,close(ar[k],v,1e-11,1e-12))
    assert total_events==len(e)
    old=csv(PREVIOUS/'validation_metrics.csv');old=old[old.arm.isin(['A','B'])]
    reused=t[t.arm.isin(['A','B'])]
    assert len(reused)==12
    reused_roundtrip_error=0.
    for _,r in reused.iterrows():
        oldrow=old[(old.seed==r.seed)&(old.arm==r.arm)&(old.policy==r.policy)].iloc[0]
        for k in old.columns:
            if isinstance(oldrow[k],str):assert r[k]==oldrow[k]
            else:reused_roundtrip_error=max(reused_roundtrip_error,close(r[k],oldrow[k],1e-12,1e-14))
    return dict(evaluation_rows=len(t),event_rows=len(e),metric_max_abs_error=maximum,event_max_abs_error=event_maximum,
        reused_AB_prediction_paths_identical=True,reused_AB_metric_CSV_roundtrip_max_abs_error=reused_roundtrip_error)


def audit_complete():
    pre,a,b,v,meta,info=audit_prepared();complete=js(OUT/'run_complete.json')
    assert complete['completed'] and complete['actual_new_GAN_fits']==9
    assert complete['reused_GAN_fits']==3 and complete['reused_MLP_fits']==6 and complete['reused_evaluation_rows']==12
    assert complete['outer_numeric_rows_read']==0 and complete['sources_unchanged'] and complete['no_adoption'] and complete['inner_screening_only']
    started=js(OUT/'training_started.json');assert started['protocol_sha256']==sha(track(OUT/'protocol_before_training.json')) and started['prepared_before_any_new_fit']
    frozen=js(OUT/'source_hashes.json')
    for path,digest in frozen.items():assert sha(track(path))==digest,path
    allgan=js(OUT/'all_GAN_training_frozen.json');assert allgan['actual_new_fits']==9 and allgan['new_completed']==complete['new_GAN_completed'] and allgan['reused_fits']==3 and allgan['no_new_validation_predictions_yet']
    fits=csv(OUT/'fit_inventory.csv');assert not fits.duplicated(['seed','arm','fit_type']).any()
    newgan=fits[(fits.fit_type=='GAN')&fits.arm.isin(NEW_ARMS)]
    assert len(newgan)==9 and newgan.actual_new_fits.eq(1).all()
    assert set(newgan.status).issubset({'completed','failed'}) and newgan.status.eq('completed').sum()==complete['new_GAN_completed']
    gchecks=[]
    for seed in SEEDS:
        for arm in NEW_ARMS:
            row=newgan[(newgan.seed==seed)&(newgan.arm==arm)].iloc[0]
            func=audit_gan if row.status=='completed' else audit_failed_gan
            gchecks.append(func(OUT/f'gan/seed_{seed}/arm_{arm}',b,arm,seed))
        # Identical warm-up trajectory for P1 vs immutable F and Q0 vs Q1.
        p=cp(OUT/f'gan/seed_{seed}/arm_P1/first_adversarial_generator_update_witness.pt')
        old=cp(PREVIOUS/f'gan/seed_{seed}/arm_F/first_adversarial_generator_update_witness.pt')
        base.states_equal(p['before'],old['before'])
        q0=cp(OUT/f'gan/seed_{seed}/arm_Q0/first_adversarial_generator_update_witness.pt')
        q1file=OUT/f'gan/seed_{seed}/arm_Q1/first_adversarial_generator_update_witness.pt'
        q1=cp(q1file)['before'] if q1file.exists() else cp(OUT/f'gan/seed_{seed}/arm_Q1/history_calibration_state.pt')['generator']
        base.states_equal(q0['before'],q1)
    gen=audit_generation(a,b,meta,info)
    qualified={(r['seed'],r['arm']):r['qualified'] for r in gen}
    pchecks=[];skipped=0
    # Repoint only read-only NumPy helper paths, without importing a runner.
    oldout,oldtrack=base.OUT,base.track;base.OUT=OUT;base.track=track
    try:
        for seed in SEEDS:
            for arm in ARMS:
                folder=OUT/f'predictor/seed_{seed}/arm_{arm}';f=js(folder/'fit_audit.json')
                if qualified[(seed,arm)]:
                    pchecks.append(base.audit_predictor(folder,arm,seed,a,v))
                else:
                    skipped+=1;assert f['status']=='not_fitted_unqualified_pool' and f['actual_new_fits']==0
                    assert not list(folder.rglob('model.pt')) and not list(folder.rglob('predictions.csv')) and not (folder/'first_update_witness.pt').exists()
    finally:base.OUT=oldout;base.track=oldtrack
    assert complete['actual_new_MLP_fits']==len(pchecks) and complete['new_evaluation_rows']==2*len(pchecks)
    mcheck=audit_metrics(v)
    assert mcheck['evaluation_rows']==12+2*len(pchecks)
    screen=js(OUT/'screening_decision.json');assert screen['primary_candidate']=='Q1' and screen['primary_policy']=='selected' and screen['no_automatic_adoption']
    metrics=csv(OUT/'validation_metrics.csv');selected=metrics[metrics.policy=='selected']
    passed=[]
    for r in screen['results']:
        seed=r['seed'];q=selected[(selected.seed==seed)&(selected.arm=='Q1')];ar=selected[(selected.seed==seed)&(selected.arm=='A')].iloc[0]
        if q.empty:assert not r['qualified'] and not r['passed'] and r['reason']=='Q1_pool_unqualified';passed.append(False);continue
        q=q.iloc[0]
        expected=dict(high_lower=q.rmse_high<ar.rmse_high,all_not_worse=q.rmse_all<=ar.rmse_all,clean_not_worse=q.rmse_clean<=ar.rmse_clean,transition_not_worse=q.rmse_transition_down<=ar.rmse_transition_down,event_amplitude_lower=q.event_peak_amplitude_rmse<ar.event_peak_amplitude_rmse,missed_events_not_more=q.n_missed_events<=ar.n_missed_events,event_time_total_error_not_more=q.matched_peak_time_absolute_error_sum<=ar.matched_peak_time_absolute_error_sum)
        assert r['qualified'] and r['requirements']==expected and r['passed']==all(expected.values());passed.append(r['passed'])
    assert len(passed)==3 and screen['all_three_passed']==all(passed)==complete['screening_passed']
    events=[json.loads(x) for x in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()];names=[r['event'] for r in events]
    assert names.count('GAN_training_completed')==9 and names.count('generation_completed')==complete['new_GAN_completed']
    assert names.count('predictor_started')==names.count('predictor_completed')==len(pchecks) and names[-1]=='pilot_complete'
    if len(pchecks):assert max(i for i,n in enumerate(names) if n=='generation_completed')<min(i for i,n in enumerate(names) if n=='predictor_started')
    for path,digest in SOURCES.items():assert sha(path)==digest,path
    actual_new_candidates=sum(r['candidates'] for r in gen if r['arm']!='P0')
    failed=int(newgan.status.eq('failed').sum())
    generator_updates=critic_updates=0
    for _,row in newgan.iterrows():
        history=csv(Path(row.folder)/'training_history.csv')
        generator_updates+=int(history.n_batches.sum())
        critic_updates+=int(3*history.loc[history.phase=='adversarial','n_batches'].sum())
    accounting=js(OUT/'candidate_accounting_correction.json')
    assert accounting['verified'] and accounting['actual_new_candidates']==actual_new_candidates and accounting['actual_reused_candidates']==20928
    assert accounting['new_GAN_complete']==complete['new_GAN_completed'] and accounting['new_GAN_partial_calibration_stops']==failed
    assert accounting['new_GAN_generator_updates']==generator_updates and accounting['new_GAN_critic_updates']==critic_updates
    assert accounting['receipt_network_fits']==accounting['receipt_optimizer_steps']==accounting['source_table_reads']==0
    for path,digest in accounting['source_hashes'].items():assert sha(track(path))==digest,path
    recovery=js(OUT/'postfit_completion_log_recovery.json')
    result=dict(status='passed',verified=True,complete=True,new_real_data_GAN_fit_attempts=9,
        new_real_data_GAN_fits_completed=int(complete['new_GAN_completed']),reused_GAN_fits=3,
        new_real_data_MLP_fits=len(pchecks),reused_MLP_fits=6,skipped_MLP_unqualified_pools=skipped,
        failed_network_fit_attempts=failed,planned_new_candidate_budget=62784,
        actual_new_candidates=actual_new_candidates,reused_candidates=20928,
        partial_GAN_calibration_stops=failed,numerical_divergence_network_failures=0,
        actual_new_GAN_generator_updates=generator_updates,actual_new_GAN_critic_updates=critic_updates,
        additive_accounting_correction_independently_verified=True,postfit_log_only_recovery_recorded=True,
        runner_candidate_count_fields_are_planned_budget_not_actual=actual_new_candidates!=62784,source_table_numeric_reads=0,
        audit_network_fits=0,audit_optimizer_steps=0,audit_AP_fits=0,all_frozen_sources_unchanged=True,
        matched_initial_parameters_and_rng_plans_exact=True,warmup_P1_matches_old_F_and_Q0_matches_Q1=True,
        unchanged_primary_hard_checks=True,all_partial_pools_excluded_from_prediction_training=True,
        calibration_exclusively_own_training_data=True,calibration_and_witness_gradients_replayed_without_optimizer_step=True,
        no_independent_symbolic_LSTM_GAN_backprop_claim=True,no_outer_evaluation=True,no_adoption=True,
        screening_passed=all(passed),prepared=pre,GAN_checks=gchecks,generation_checks=gen,predictor_checks=pchecks,metrics_events=mcheck)
    write(REVIEW/'independent_source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:v for k,v in result.items() if k not in ('prepared','GAN_checks','generation_checks','predictor_checks')}
    receipt.update(auditor_script_sha256=sha(__file__),audit_sha256=sha(REVIEW/'integrity_audit.json'),sources_checked=len(SOURCES))
    write(REVIEW/'independent_audit_receipt.json',receipt)
    return receipt


def forbid(*args,**kwargs):raise AssertionError('Audit cannot execute optimizer.step')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepared',action='store_true');parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);torch.optim.Adam.step=forbid
    track(__file__);track(ROOT/'audit_seasonal_pilot_20261017.py')
    # NumPy helper I/O must participate in this audit's file receipt.
    base.track=track
    with threadpool_limits(limits=1):
        if args.prepared:
            result,*_=audit_prepared();result['source_hashes']=SOURCES.copy();write(REVIEW/'prepared_audit.json',result)
            print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},ensure_ascii=False,indent=2))
        elif args.audit:print(json.dumps(audit_complete(),ensure_ascii=False,indent=2))
        else:parser.error('Choose --prepared or --audit')


if __name__=='__main__':main()
