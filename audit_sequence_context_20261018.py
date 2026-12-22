"""Zero-fit independent audit of the matched-capacity sequence-context study.

No training runner or model class is imported. NumPy reconstructs context,
convolution forward/VJP, both initial composite updates, and Adam moments.
Numerical source parsing is capped at the first2557 rows through2022-02-28.
"""
from pathlib import Path
import json
import audit_peak_window_timing_20261018 as prior
import sequence_context_math_20261018 as gm
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/sequence_context_20261018'
OLD=ROOT/'outputs/peak_environment_delta_20261018'
REVIEW=ROOT/'diagnostics/sequence_context_review_audit_20261018'
SEEDS=[42,2026,3407]
ARMS={'P_pool':dict(context='pooled',boundary=0.),'O_order':dict(context='ordered',boundary=0.),
      'B_boundary':dict(context='ordered',boundary=.002)}
EXTRA=['conv_a.weight','conv_a.bias','conv_b.weight','conv_b.bias','context_head.weight']
SOURCES={}
close,sha,tn=prior.close,prior.sha,prior.tn
scores,eligible,rank,field_error=prior.scores,prior.eligible,prior.rank,prior.field_error


def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def cp(p):return torch.load(track(p),map_location='cpu',weights_only=False)
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def modes(c):
    std=np.repeat(c.std(axis=2,ddof=0)[:,:,None],7,axis=2)
    mean=np.repeat(c.mean(axis=2)[:,:,None],7,axis=2)
    return dict(ordered=np.concatenate([c,std],axis=1),pooled=np.concatenate([mean,std],axis=1))


def verify_setup(a,v):
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv']:
        assert sha(track(OUT/name))==sha(track(OLD/name)),name
    ref=js(OUT/'training_reference.json');r=ref['reference']
    assert a['X_raw'].shape==(2178,46) and v['X_raw'].shape==(365,46)
    expected_train=pd.date_range('2015-03-08','2021-02-21').strftime('%Y-%m-%d').to_numpy(str)
    expected_val=pd.date_range('2021-03-01','2022-02-28').strftime('%Y-%m-%d').to_numpy(str)
    np.testing.assert_array_equal(a['dates'],expected_train);np.testing.assert_array_equal(v['dates'],expected_val)
    close(a['X_normalized'],(a['X_raw']-a['X_mean'])/a['X_scale'],1e-12,1e-12)
    close(a['y_normalized'],(a['y_raw']-r['y_min'])/r['y_span'],0,0)
    raw=pd.read_csv(track(ROOT/'data/supplied_data.csv'),nrows=2557,float_precision='round_trip')
    dates=pd.to_datetime(raw.Date.astype(str),format='%Y%m%d').dt.strftime('%Y-%m-%d').to_numpy(str)
    assert len(raw)==2557 and dates[-1]=='2022-02-28' and dates[0]=='2015-03-01'
    np.testing.assert_array_equal(dates,pd.date_range('2015-03-01','2022-02-28').strftime('%Y-%m-%d').to_numpy(str))
    raw['RH']=raw.RH.clip(0,100)
    raw['WS']=np.hypot(raw.U10,raw.V10);raw['DI']=raw.BLH*raw.WS;raw['RI_proxy']=raw.NO2+raw.MDA8
    env=raw[ref['feature_names'][:20]].to_numpy(float);pm=raw.PM25.to_numpy(float)
    witness=bank(OUT/'context_build_witness.npz');ti=np.arange(7,2185);vi=np.arange(2192,2557)
    close(a['endpoint_ids'],ti,0,0);close(witness['validation_ids'],vi,0,0)
    close(env[ti],a['X_raw'][:,:20],0,0);close(env[vi],v['X_raw'][:,:20],0,0)
    close(pm[ti],a['y_raw'],0,0);close(pm[vi],v['y_raw'],0,0)
    np.testing.assert_array_equal(witness['prefix_dates'],dates)
    close(witness['prefix_env'],env,0,0);close(witness['prefix_pm'],pm,0,0)
    close(witness['env_mean'],a['X_mean'][:20],0,0);close(witness['env_scale'],a['X_scale'][:20],0,0)
    close(witness['y_min'],r['y_min'],0,0);close(witness['y_span'],r['y_span'],0,0)
    contexts={}
    for name,ids in [('train',ti),('validation',vi)]:
        prefix='training' if name=='train' else name
        ei=ids[:,None]+np.arange(-6,1);pi=ids[:,None]+np.arange(-7,0)
        close(witness[prefix+'_env_ids'],ei,0,0);close(witness[prefix+'_pm_ids'],pi,0,0)
        assert (ei<=ids[:,None]).all() and (pi<ids[:,None]).all() and min(ei.min(),pi.min())>=0
        normal=np.concatenate([((env[ei]-a['X_mean'][:20])/a['X_scale'][:20]).transpose(0,2,1),
            ((pm[pi]-r['y_min'])/r['y_span'])[:,None,:]],axis=1)
        context=bank(OUT/f'{name}_context.npz');close(context['normalized21'],normal,0,0)
        for mode,values in modes(normal).items():close(context[mode],values,0,0)
        contexts[name]=context
    bd=bank(OUT/'real_boundary_pairs.npz');high=a['y_raw']>75
    right=np.flatnonzero(high[:-1]!=high[1:])+1;indices=np.column_stack([right-1,right])
    close(bd['indices'],indices,0,0);close(bd['high_labels'],high[indices].astype(float),0,0)
    np.testing.assert_array_equal(bd['dates'],a['dates'][indices])
    assert np.all(np.diff(a['endpoint_ids'][indices],axis=1)==1) and (bd['high_labels'][:,0]!=bd['high_labels'][:,1]).all()
    support=js(OUT/'context_support.json')
    assert support['boundary_pairs']==len(indices) and support['boundary_positions']==2*len(indices)
    assert support['source_numeric_rows_parsed']==2557 and support['source_end']=='2022-02-28'
    assert support['latest_training_env_date']=='2021-02-21' and support['latest_training_pm_date']=='2021-02-20'
    assert support['no_synthetic_boundary_pairs'] and support['no_future_numeric_read']
    for seed in SEEDS:
        initial=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt');old=cp(OLD/f'shared/seed_{seed}/predictor_initial.pt')
        assert set(initial)==set(old)|set(EXTRA)
        for key,value in old.items():close(tn(initial[key]),tn(value),0,0)
        close(tn(initial['context_head.weight']),np.zeros((64,16)),0,0)
        shapes={'conv_a.weight':(16,42,3),'conv_a.bias':(16,), 'conv_b.weight':(16,16,3),
            'conv_b.bias':(16,),'context_head.weight':(64,16)}
        assert all(tuple(initial[n].shape)==shape for n,shape in shapes.items())
        assert sum(initial[n].numel() for n in initial if n.endswith('.weight') or n.endswith('.bias'))==8961
        original,_,_=gm.vjp(a['X_normalized'][:256],None,initial,np.zeros(256))
        for mode in ['pooled','ordered']:
            pred,_,_=gm.vjp(a['X_normalized'][:256],contexts['train'][mode][:256],initial,np.zeros(256))
            close(pred,original,0,0)
        for name in ['training_plan.npz']:
            assert sha(track(OUT/f'shared/seed_{seed}'/name))==sha(track(OLD/f'shared/seed_{seed}'/name))
        assert sha(track(OUT/f'generation/seed_{seed}/accepted.npz'))==sha(track(OLD/f'generation/seed_{seed}/accepted.npz'))
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');assert aux['X_raw'].shape==(109,46)
        positions=aux['source_positions'];assert positions.min()>=0 and positions.max()<len(ti)
        normal=contexts['train']['normalized21'][positions].copy()
        normal[:,:20,-1]=(aux['X_raw'][:,:20]-a['X_mean'][:20])/a['X_scale'][:20]
        ac=bank(OUT/f'generation/seed_{seed}/context.npz');close(ac['normalized21'],normal,0,0)
        for mode,values in modes(normal).items():close(ac[mode],values,0,0)
        close(normal[:,:20,:-1],contexts['train']['normalized21'][positions,:20,:-1],0,0)
        close(normal[:,20,:],contexts['train']['normalized21'][positions,20,:],0,0)
        close(aux['X_raw'][:,26:],aux['X_raw'][:,:20]-env[ti[positions]-1],1e-9,1e-12)
        order=bank(OUT/f'shared/seed_{seed}/boundary_orders.npz')['orders'];rng=np.random.default_rng(seed+181021)
        close(order,np.stack([rng.permutation(len(indices)) for _ in range(200)]),0,0)
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
        assert plan['real_orders'].shape==(200,2178) and plan['aux_orders'].shape==(200,109)
        close(np.sort(plan['real_orders'],axis=1),np.broadcast_to(np.arange(2178),(200,2178)),0,0)
        close(np.sort(plan['aux_orders'],axis=1),np.broadcast_to(np.arange(109),(200,109)),0,0)
    cached=csv(OUT/'cached_controls.csv');old=csv(OLD/'validation_metrics.csv')
    old=old[old.arm.isin(['D_mse','D_p01'])].reset_index(drop=True)
    pd.testing.assert_frame_equal(cached.drop(columns='reused').reset_index(drop=True),old,check_dtype=False,check_exact=True)
    assert cached.reused.all()
    return cached,contexts,bd


def composite(state,rx,rc,ry,ax,ac,ay,bx,bc,by,cfg):
    x=np.concatenate([rx,ax]);c=np.concatenate([rc,ac]);y=np.r_[ry,ay]
    weight=np.r_[np.ones(len(ry)),np.full(len(ay),.1)]
    point,_,_,grads=gm.positive_forward_gradient(x,c,y,weight,state)
    boundary=0.
    if cfg['boundary']:
        _,raw,_=gm.vjp(bx,bc,state,np.zeros(len(bx)));logits=(raw-75.)/10.
        boundary=float(np.mean(np.logaddexp(0.,logits)-by*logits))
        derivative=cfg['boundary']*(np.exp(-np.logaddexp(0.,-logits))-by)/len(by)/10.*float(tn(state['y_span']))
        _,_,bg=gm.vjp(bx,bc,state,derivative)
        grads={n:grad+bg[n] for n,grad in grads.items()}
    return dict(objective=point+cfg['boundary']*boundary,point_loss=point,boundary_loss=boundary),grads


def adam_update(state,grads,before,step):
    pg=before['param_groups'][0]
    assert pg['lr']==.001 and tuple(pg['betas'])==(.9,.999) and pg['eps']==1e-8 and pg['weight_decay']==0
    assert pg['amsgrad'] is False and pg['maximize'] is False and pg['foreach'] is False
    # NumPy VJP returns the exact named-parameter insertion order.
    assert len(pg['params'])==len(grads)
    updated={};moments={}
    for (name,grad),key in zip(grads.items(),pg['params']):
        old=before['state'].get(key)
        if old is None:
            assert step==1;mean=np.zeros_like(grad);square=np.zeros_like(grad)
        else:
            assert int(float(old['step']))==step-1
            mean=tn(old['exp_avg']);square=tn(old['exp_avg_sq'])
        mean=.9*mean+.1*grad;square=.999*square+.001*grad**2
        after=tn(state[name])-.001/(1-.9**step)*mean/(np.sqrt(square)/np.sqrt(1-.999**step)+1e-8)
        updated[name]=after;moments[name]=dict(exp_avg=mean,exp_avg_sq=square)
    return updated,moments


def audit_fit(seed,arm,a,v,contexts,bd,guard):
    folder=OUT/f'predictor/seed_{seed}/arm_{arm}';fit=js(folder/'fit_audit.json');cfg=ARMS[arm]
    for key,value in cfg.items():assert fit[key]==value
    assert fit['status']=='completed' and fit['epochs']==200 and fit['optimizer_steps']==1800 and fit['actual_new_fits']==1
    assert fit['trainable_parameters']==8961 and fit['pointwise_batch_invariance_checked']
    initial=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt');plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
    bo=bank(OUT/f'shared/seed_{seed}/boundary_orders.npz')['orders']
    aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')[cfg['context']]
    ref=js(OUT/'training_reference.json');r=ref['reference']
    x=a['X_normalized'];cx=contexts['train'][cfg['context']];vc=contexts['validation'][cfg['context']]
    ax=(aux['X_raw']-a['X_mean'])/a['X_scale'];ay=(aux['y_raw']-r['y_min'])/r['y_span']
    vx=(v['X_raw']-a['X_mean'])/a['X_scale']
    errs=dict(objective=0.,gradient=0.,Adam_update=0.,Adam_moment=0.)
    prev=None
    for step in [1,2]:
        witness=cp(folder/f'update_{step}_witness.pt');state=witness['before']
        if step==1:prior.maths.states_equal(state,initial);assert not witness['optimizer_before']['state']
        else:
            prior.maths.states_equal(state,prev['after'])
            assert set(witness['optimizer_before']['state'])==set(prev['optimizer_after']['state'])
            for key,st in witness['optimizer_before']['state'].items():
                for name in ['step','exp_avg','exp_avg_sq']:close(tn(st[name]),tn(prev['optimizer_after']['state'][key][name]),0,0)
        ids=plan['real_orders'][0,(step-1)*256:step*256]
        ai=np.array_split(plan['aux_orders'][0],9)[step-1];bi=np.array_split(bo[0],9)[step-1]
        bidx=bd['indices'][bi].reshape(-1)
        for key,value in [('real_ids',ids),('aux_ids',ai),('boundary_ids',bi),('boundary_indices',bidx)]:close(tn(witness[key]),value,0,0)
        arrays=[x[ids],cx[ids],a['y_normalized'][ids],ax[ai],ac[ai],ay[ai],x[bidx],cx[bidx],bd['high_labels'][bi].reshape(-1)]
        keys=['real_X','real_context','real_y','aux_X','aux_context','aux_y','boundary_X','boundary_context','boundary_y']
        for key,value in zip(keys,arrays):close(tn(witness[key]),value,0,0)
        assert witness['step']==step and witness['coefficients']==cfg and witness['threshold']==75. and witness['temperature']==10.
        components,grads=composite(state,*arrays,cfg)
        for key,value in components.items():errs['objective']=max(errs['objective'],close(witness[key],value,1e-12,1e-10))
        assert set(witness['gradients'])==set(grads)
        # State order and optimizer parameter order: context head follows Conv layers.
        order=[n for n in state if n in grads];assert set(order)==set(grads)
        grads={n:grads[n] for n in order}
        updated,moments=adam_update(state,grads,witness['optimizer_before'],step)
        for n in grads:
            errs['gradient']=max(errs['gradient'],close(tn(witness['gradients'][n]),grads[n],2e-12,1e-8))
            errs['Adam_update']=max(errs['Adam_update'],close(tn(witness['after'][n]),updated[n],2e-11,1e-8))
        opt=witness['optimizer_after'];pg=opt['param_groups'][0]
        for name,key in zip(grads,pg['params']):
            assert int(float(opt['state'][key]['step']))==step
            for field in ['exp_avg','exp_avg_sq']:
                errs['Adam_moment']=max(errs['Adam_moment'],close(tn(opt['state'][key][field]),moments[name][field],1e-12,1e-8))
        if step==1:
            for key in EXTRA[:-1]:close(grads[key],np.zeros_like(grads[key]),0,0)
        else:
            assert max(np.max(abs(grads[key])) for key in EXTRA[:-1])>0,'Second update must exercise conv gradients'
        prev=witness
    trajectory=bank(folder/'validation_trajectory.npz')['raw_predictions'];h=csv(folder/'training_history.csv')
    assert trajectory.shape==(200,365) and len(h)==200 and np.isfinite(trajectory).all() and (trajectory>=0).all()
    close(h.optimizer_steps,np.arange(1,201)*9,0,0);close(h.epoch,np.arange(1,201),0,0)
    metric_error=0.
    for epoch,pred in enumerate(trajectory,1):
        m,_=scores(v['dates'],v['y_raw'],v['observed_lag1'],pred)
        m.update(epoch=epoch,timing_eligible=eligible(m,guard))
        for key,value in m.items():
            if key in h.columns:metric_error=max(metric_error,field_error(h.iloc[epoch-1][key],value))
    possible=[row for row in h.to_dict('records') if row['timing_eligible']]
    te=min(possible,key=rank)['epoch'] if possible else None;re=int(h.rmse_all.argmin())+1
    assert fit['rmse_epoch']==re and fit['timing_epoch']==te
    forward_error=batch_error=0.;cp_count=0
    for policy,epoch in [('rmse_selected',re),('timing_selected',te),('fixed200',200)]:
        if epoch is None:
            assert js(folder/policy/'not_eligible.json')['reason']=='no epoch met frozen guards'
            assert not (folder/policy/'model.pt').exists();continue
        checkpoint=cp(folder/policy/'model.pt');cp_count+=1
        assert checkpoint['epoch']==epoch and checkpoint['seed']==seed and checkpoint['arm']==arm
        assert checkpoint['training_end']=='2021-02-21' and checkpoint['validation_end']=='2022-02-28'
        assert checkpoint['feature_names']==ref['feature_names'] and len(checkpoint['feature_names'])==46
        assert checkpoint['context_length']==7 and checkpoint['context_channels']==42 and checkpoint['context_mode']==cfg['context']
        close(tn(checkpoint['X_mean']),a['X_mean'],0,0);close(tn(checkpoint['X_scale']),a['X_scale'],0,0)
        close(tn(checkpoint['context_env_mean']),a['X_mean'][:20],0,0);close(tn(checkpoint['context_env_scale']),a['X_scale'][:20],0,0)
        st=checkpoint['model_state'];_,raw,_=gm.vjp(vx,vc,st,np.zeros(len(vx)))
        forward_error=max(forward_error,close(raw,trajectory[epoch-1],1e-10,1e-12))
        if policy=='fixed200':
            sa={key:tn(value) for key,value in st.items()}
            enc=np.maximum(gm.causal_conv(np.maximum(gm.causal_conv(vc,sa['conv_a.weight'],sa['conv_a.bias'],1),0.),
                sa['conv_b.weight'],sa['conv_b.bias'],2),0.)[:,:,-1]
            diagnostics=dict(context_head_norm=np.linalg.norm(sa['context_head.weight']),
                conv_a_displacement=np.linalg.norm(sa['conv_a.weight']-tn(initial['conv_a.weight'])),
                conv_b_displacement=np.linalg.norm(sa['conv_b.weight']-tn(initial['conv_b.weight'])),
                validation_last_encoding_std=enc.std(ddof=1),
                validation_last_encoding_positive_fraction=np.mean(enc>0))
            for key,value in diagnostics.items():close(fit[key],value,1e-10,1e-12)
            assert diagnostics['context_head_norm']>0 and diagnostics['conv_a_displacement']>0 and diagnostics['conv_b_displacement']>0
        for val in checkpoint['optimizer_state']['state'].values():assert int(float(val['step']))==9*epoch
        f=csv(folder/policy/'predictions.csv');close(f.predicted_pm25,trajectory[epoch-1],0,0)
        close(f.observed_pm25,v['y_raw'],0,0);close(f.observed_lag1,v['observed_lag1'],0,0)
        np.testing.assert_array_equal(f.date.to_numpy(str),v['dates'])
        _,one,_=gm.vjp(vx[:1],vc[:1],st,np.zeros(1))
        px=vx[:2].copy();pc=vc[:2].copy();px[1:]=px[1:]*100+100;pc[1:]=pc[1:]*100+100
        _,mixed,_=gm.vjp(px,pc,st,np.zeros(2))
        batch_error=max(batch_error,close(one,raw[:1],1e-10,1e-12),close(mixed[:1],raw[:1],1e-10,1e-12))
    return dict(seed=seed,arm=arm,passed=True,timing_epoch=te,rmse_epoch=re,first_two_updates=errs,
        all200_metric_error=metric_error,checkpoint_forward_error=forward_error,checkpoints=cp_count,
        pointwise_future_row_independence_error=batch_error,first_step_zero_encoder_gradients_expected=True,
        second_step_nonzero_encoder_gradients_checked=True)


def decision_for(t,control,primary,decision):
    assert decision['primary']==primary and decision['matched_control']==control and decision['policy']=='timing_selected'
    selected=t[t.policy.eq('timing_selected')];improved=[];solved=[]
    assert len(decision['results'])==3
    for row in decision['results']:
        c=selected[selected.seed.eq(row['seed'])&selected.arm.eq(control)]
        q=selected[selected.seed.eq(row['seed'])&selected.arm.eq(primary)]
        if c.empty or q.empty:
            assert not row['qualified'] and not row['timing_improved'] and not row['solved']
            improved.append(False);solved.append(False);continue
        c=c.iloc[0];q=q.iloc[0]
        req=dict(weighted_lag_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_events_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            high_guard=q.rmse_high<=1.1*c.rmse_high,event_amplitude_guard=q.event_peak_amplitude_rmse<=1.1*c.event_peak_amplitude_rmse)
        ok=all(req.values());done=bool(ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        assert row['requirements']==req and row['timing_improved']==ok and row['solved']==done
        assert row['highest_event_offset_days']==q.highest_event_offset_days
        improved.append(ok);solved.append(done)
    assert decision['timing_improved_all_three']==all(improved) and decision['lag_solved_all_three']==all(solved)


def main():
    torch.set_num_threads(1)
    torch.optim.Adam.step=lambda *args,**kw:(_ for _ in ()).throw(AssertionError('No optimizer steps in audit'))
    for name in ['audit_sequence_context_20261018.py','audit_peak_window_timing_20261018.py',
                 'audit_seasonal_pilot_20261017.py','check_peak_delta_math_20261018.py',
                 'window_timing_loss_20261018.py','sequence_context_math_20261018.py']:track(ROOT/name)
    ready=js(OUT/'run_complete.json');assert ready['completed'] and ready['actual_new_predictor_fits']==9 and ready['new_GAN_fits']==0
    protocol_record=js(OUT/'protocol_before_training.json');protocol=protocol_record['protocol']
    assert protocol['arms']==ARMS and protocol['primary']=='O_order' and protocol['matched_control']=='P_pool'
    assert protocol['training_end']=='2021-02-21' and protocol['numeric_cap']=='2022-02-28'
    assert protocol['boundary_coefficient']==.002 and protocol['boundary_temperature']==10.
    preflight=js(OUT/'pretraining_check.json');assert preflight['passed'] and js(OUT/'initialization_check.json')['passed']
    started=js(OUT/'training_started.json')
    assert started['planned_new_predictor_fits']==9 and started['new_GAN_fits']==0
    assert started['protocol_sha256']==sha(OUT/'protocol_before_training.json')
    assert protocol_record['time']<preflight['time']<started['time']<ready['time']
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz')
    cached,contexts,bd=verify_setup(a,v);guards=csv(OUT/'guard_reference_A.csv').set_index('seed')
    with threadpool_limits(limits=1):checks=[audit_fit(s,arm,a,v,contexts,bd,guards.loc[s]) for s in SEEDS for arm in ARMS]
    inv=csv(OUT/'fit_inventory.csv');assert len(inv)==9 and inv.actual_new_fits.sum()==9
    assert set(zip(inv.seed,inv.arm))=={(s,arm) for s in SEEDS for arm in ARMS}
    t=csv(OUT/'validation_metrics.csv');events=csv(OUT/'event_metrics.csv')
    assert len(t)==sum(c['checkpoints'] for c in checks) and len(events)==12*len(t)
    assert not t.reused.any() and ready['evaluation_rows']==len(t)
    combined=pd.concat([cached,t],ignore_index=True);diagnostics=[];merges=[];error=0.
    for row in combined.itertuples():
        f=csv(row.prediction_path);assert f.date.tolist()==v['dates'].tolist()
        close(f.observed_pm25,v['y_raw'],0,0);close(f.observed_lag1,v['observed_lag1'],0,0)
        pred=f.predicted_pm25.to_numpy(float);m,rows=scores(v['dates'],v['y_raw'],v['observed_lag1'],pred)
        for key,value in m.items():
            if hasattr(row,key):error=max(error,field_error(getattr(row,key),value))
        if not row.reused:
            actual=events[events.seed.eq(row.seed)&events.arm.eq(row.arm)&events.policy.eq(row.policy)].sort_values('event_id')
            assert len(actual)==12
            for (_,actualrow),expected in zip(actual.iterrows(),rows):
                for key,value in expected.items():error=max(error,field_error(actualrow[key],value))
        summary,merged=prior.detection_diagnostics(v['dates'],v['y_raw'],pred,rows,row.seed,row.arm,row.policy,bool(row.reused))
        diagnostics.append(summary);merges.extend(merged)
    decision=js(OUT/'screening_decision.json')
    decision_for(combined,'P_pool','O_order',decision)
    decision_for(combined,'D_mse','O_order',decision['practical_reference'])
    decision_for(combined,'O_order','B_boundary',decision['boundary_secondary'])
    assert decision['timing_improved_all_three']==ready['timing_improved_all_three']
    assert decision['lag_solved_all_three']==ready['lag_solved_all_three']
    assert decision['practical_reference']['lag_solved_all_three']==ready['practical_reference_solved']
    frozen=js(OUT/'source_hashes.json')
    for p,h in frozen.items():assert sha(track(p))==h,p
    for p,h in SOURCES.items():assert sha(p)==h,p
    if REVIEW.exists():raise FileExistsError('No overwrite of audit outputs')
    REVIEW.mkdir(parents=True)
    pd.DataFrame(diagnostics).to_csv(REVIEW/'independent_daily_detection.csv',index=False)
    mergecols=['seed','arm','policy','reused','predicted_event_id','predicted_start','predicted_end',
        'strict_true_event_ids','n_strict_true_events','ordinary_bridge_days']
    pd.DataFrame(merges,columns=mergecols).to_csv(REVIEW/'independent_merged_predicted_runs.csv',index=False)
    result=dict(verified=True,new_predictor_fits=9,new_GAN_fits=0,audit_fits=0,audit_optimizer_steps=0,
        raw_source_rows_parsed=2557,maximum_numeric_date='2022-02-28',no_outer_evaluation=True,
        context_normalized_channels=21,context_encoded_channels=42,context_steps=7,trainable_parameters_per_model=8961,
        boundary_pairs=len(bd['indices']),boundary_synthetic_pairs=0,
        original46_inputs_scalers_aux_pools_orders_byte_identical=True,base_initial_parameters_exact_old46=True,
        full_initial_state_same_across_arms=True,zero_head_initial_function_preserved=True,
        context_values_and_chronology_independently_rebuilt=True,synthetic_native_history_preserved=True,
        first_two_complete_objectives_gradients_Adam_updates_moments_independently_verified=True,
        all200_selection_metrics_independently_recomputed=True,cached_control_rows=len(cached),cached_control_fits_repeated=0,
        evaluation_rows=len(t),event_rows=len(events),combined_diagnostic_rows=len(diagnostics),merged_run_rows=len(merges),
        event_and_summary_error=error,inference_future_row_independence_checked=True,
        primary_solved=ready['lag_solved_all_three'],source_files_unchanged=True,checks=checks)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:value for k,value in result.items() if k!='checks'}
    receipt.update(sources_checked=len(SOURCES),auditor_sha256=sha(__file__),integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
