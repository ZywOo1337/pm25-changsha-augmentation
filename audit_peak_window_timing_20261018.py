"""Independent, zero-fit audit of the nine real-window timing trajectories.

No training runner is imported.  NumPy reconstructs the positive 46-input
MLP, complete first objective/gradient, Adam arithmetic and saved predictions.
The window-loss NumPy oracle uses its separate DP-built path enumeration.
Only saved training/validation artifacts through 2022-02-28 are parsed.
"""
from pathlib import Path
import json
import audit_seasonal_pilot_20261017 as maths
import check_peak_delta_math_20261018 as gm
import window_timing_loss_20261018 as wl
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_window_timing_20261018'
OLD=ROOT/'outputs/peak_environment_delta_20261018'
REVIEW=ROOT/'diagnostics/peak_window_timing_review_20261018'
SEEDS=[42,2026,3407]
ARMS={'S_slope':dict(slope=.25,dilate=0.),'T_dilate':dict(slope=0.,dilate=.02),
      'J_joint':dict(slope=.25,dilate=.02)}
SOURCES={}
close,sha,tn=maths.close,maths.sha,maths.tensor_numpy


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


def event_scores(dates,y,pred):
    rows,stats=maths.independent_event_metrics(dates,y,pred)
    weight=np.array([max(r['observed_peak']-75,1) for r in rows])
    cost=np.array([abs(r['peak_offset_days']) if r['matched'] else 3 for r in rows])
    on=np.array([r['matched'] and r['peak_offset_days']==0 for r in rows])
    top=max(rows,key=lambda r:r['observed_peak'])
    stats.update(weighted_timing_cost=float((weight*cost).sum()/weight.sum()),
        weighted_on_time_fraction=float((weight*on).sum()/weight.sum()),
        on_time_events=int(on.sum()),on_time_fraction=float(on.mean()),
        highest_event_matched=top['matched'],highest_event_offset_days=top['peak_offset_days'])
    return rows,stats


def scores(dates,y,lag,pred):
    result=maths.independent_metrics(y,lag,pred)
    rows,em=event_scores(dates,y,pred);result.update(em)
    err=pred-y;i=int(np.argmax(y));j=int(np.argmax(pred))
    result.update(n=len(y),r2=float(1-np.sum(err**2)/np.sum((y-y.mean())**2)),
        mae=float(np.mean(abs(err))),false_alarm_count=int(np.sum((y<=75)&(pred>75))),
        missed_high_count=int(np.sum((y>75)&(pred<=75))),
        peak_observed=float(y[i]),peak_date=str(dates[i]),peak_prediction=float(pred[i]),
        maximum_prediction=float(pred[j]),maximum_prediction_date=str(dates[j]),
        global_peak_date_offset_days=int((np.datetime64(dates[j])-np.datetime64(dates[i]))/np.timedelta64(1,'D')))
    return result,rows


def eligible(r,g):
    return bool(r['rmse_all']<=1.1*g.rmse_all and r['rmse_clean']<=1.05*g.rmse_clean and
        r['n_missed_events']<=g.n_missed_events and r['n_false_predicted_events']<=g.n_false_predicted_events+1)
def rank(r):return (r['weighted_timing_cost'],-r['weighted_on_time_fraction'],r['n_false_predicted_events'],r['event_peak_amplitude_rmse'],r['rmse_all'],r['epoch'])


def field_error(actual,expected):
    if expected is None or (isinstance(expected,float) and np.isnan(expected)):
        assert pd.isna(actual);return 0.
    if isinstance(expected,str):assert actual==expected;return 0.
    if isinstance(expected,(bool,np.bool_)):assert bool(actual)==bool(expected);return 0.
    return close(actual,expected,1e-10,1e-12)


def verify_setup(a,v,w):
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv']:
        assert sha(track(OUT/name))==sha(track(OLD/name)),name
    assert a['X_raw'].shape==(2178,46) and v['X_raw'].shape==(365,46)
    assert min(a['dates'].tolist())=='2015-03-08' and max(a['dates'].tolist())=='2021-02-21'
    assert v['dates'].tolist()==pd.date_range('2021-03-01','2022-02-28').strftime('%Y-%m-%d').tolist()
    assert np.all(np.diff(a['dates'].astype('datetime64[D]'))==np.timedelta64(1,'D'))
    close(a['X_normalized'],(a['X_raw']-a['X_mean'])/a['X_scale'],1e-12,1e-12)
    ref=js(OUT/'training_reference.json')['reference']
    close(a['y_normalized'],(a['y_raw']-ref['y_min'])/ref['y_span'],0,0)
    high=a['y_raw']>75
    starts=np.flatnonzero(high&~np.r_[False,high[:-1]])
    ends=np.flatnonzero(high&~np.r_[high[1:],False])
    peaks=np.array([s+int(np.argmax(a['y_raw'][s:e+1])) for s,e in zip(starts,ends)])
    expected=peaks[:,None]+np.arange(-2,3)
    assert expected.shape==(129,5) and expected.min()>=0 and expected.max()<len(a['y_raw'])
    assert len(np.unique(expected))==583
    close(w['indices'],expected,0,0);close(w['peaks'],peaks,0,0)
    close(w['y_raw'],a['y_raw'][expected],0,0);close(w['y_normalized'],a['y_normalized'][expected],0,0)
    np.testing.assert_array_equal(w['dates'],a['dates'][expected])
    assert max(w['dates'].ravel().tolist())=='2021-02-13'
    support=js(OUT/'window_support.json')
    assert support['windows']==129 and support['positions']==645 and support['unique_dates']==583
    assert support['synthetic_windows']==0 and support['all_real'] and support['no_cross_cutoff']
    for seed in SEEDS:
        for name in ['predictor_initial.pt','training_plan.npz']:
            assert sha(track(OUT/f'shared/seed_{seed}'/name))==sha(track(OLD/f'shared/seed_{seed}'/name))
        assert sha(track(OUT/f'generation/seed_{seed}/accepted.npz'))==sha(track(OLD/f'generation/seed_{seed}/accepted.npz'))
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');assert aux['X_raw'].shape==(109,46)
        order=bank(OUT/f'shared/seed_{seed}/window_orders.npz')['orders']
        rng=np.random.default_rng(seed+181019)
        close(order,np.stack([rng.permutation(129) for _ in range(200)]),0,0)
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
        assert plan['real_orders'].shape==(200,2178) and plan['aux_orders'].shape==(200,109)
        close(np.sort(plan['real_orders'],axis=1),np.broadcast_to(np.arange(2178),(200,2178)),0,0)
        close(np.sort(plan['aux_orders'],axis=1),np.broadcast_to(np.arange(109),(200,109)),0,0)
    cached=csv(OUT/'cached_controls.csv');prior=csv(OLD/'validation_metrics.csv')
    prior=prior[prior.arm.isin(['D_mse','D_p01'])].reset_index(drop=True)
    pd.testing.assert_frame_equal(cached.drop(columns='reused').reset_index(drop=True),prior,check_dtype=False,check_exact=True)
    assert cached.reused.all()
    return cached


def composite(initial,rx,ry,ax,ay,wx,wy,cfg):
    x=np.concatenate([rx,ax]);target=np.r_[ry,ay]
    weight=np.r_[np.ones(len(ry)),np.full(len(ay),.1)]
    point,_,_,grad=gm.positive_forward_gradient(x,target,weight,initial)
    wp,_,_=gm.vjp(wx,initial,np.zeros(len(wx)));wp=wp.reshape(-1,5)
    terms=wl.numpy_components_and_grad(wp,wy,gamma=.01)
    derivative=cfg['slope']*terms['d_slope']+cfg['dilate']*(.5*terms['d_shape']+.5*terms['d_time'])
    _,_,auxgrad=gm.vjp(wx,initial,derivative.ravel())
    gradients={n:g+auxgrad[n] for n,g in grad.items()}
    slope=terms['slope'] if cfg['slope'] else 0.
    shape=terms['shape'] if cfg['dilate'] else 0.
    temporal=terms['time'] if cfg['dilate'] else 0.
    loss=point+cfg['slope']*slope+cfg['dilate']*(.5*shape+.5*temporal)
    return dict(objective=loss,point_loss=point,slope_loss=slope,shape_loss=shape,temporal_loss=temporal),gradients


def audit_fit(seed,arm,a,v,w,guard):
    folder=OUT/f'predictor/seed_{seed}/arm_{arm}';fit=js(folder/'fit_audit.json');cfg=ARMS[arm]
    for key,value in cfg.items():assert fit[key]==value
    assert fit['status']=='completed' and fit['epochs']==200 and fit['optimizer_steps']==1800 and fit['actual_new_fits']==1
    initial=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt')
    plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
    wo=bank(OUT/f'shared/seed_{seed}/window_orders.npz')['orders']
    aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ref=js(OUT/'training_reference.json')
    witness=cp(folder/'first_update_witness.pt');maths.states_equal(witness['before'],initial)
    ids=plan['real_orders'][0,:256];ai=np.array_split(plan['aux_orders'][0],9)[0];wi=np.array_split(wo[0],9)[0]
    for key,value in [('real_ids',ids),('aux_ids',ai),('window_ids',wi),('window_indices',w['indices'][wi])]:close(tn(witness[key]),value,0,0)
    x=a['X_normalized'];ax=(aux['X_raw']-a['X_mean'])/a['X_scale'];vx=(v['X_raw']-a['X_mean'])/a['X_scale']
    ay=(aux['y_raw']-ref['reference']['y_min'])/ref['reference']['y_span']
    arrays=[x[ids],a['y_normalized'][ids],ax[ai],ay[ai],x[w['indices'][wi].ravel()],a['y_normalized'][w['indices'][wi]]]
    for key,value in zip(['real_X','real_y','aux_X','aux_y','window_X','window_y'],arrays):close(tn(witness[key]),value,0,0)
    assert witness['coefficients']==cfg and witness['alpha']==.5 and witness['gamma']==.01
    components,grads=composite(initial,*arrays,cfg)
    objerr=max(close(witness[key],value,1e-12,1e-10) for key,value in components.items())
    assert set(witness['gradients'])==set(grads)
    updated,moments=maths.first_adam({n:initial[n] for n in grads},grads)
    graderr=updateerr=0.
    for n in grads:
        graderr=max(graderr,close(tn(witness['gradients'][n]),grads[n],1e-12,1e-9))
        updateerr=max(updateerr,close(tn(witness['after'][n]),updated[n],1e-12,1e-9))
    opt=witness['optimizer_after'];pg=opt['param_groups'][0]
    assert pg['lr']==.001 and tuple(pg['betas'])==(.9,.999) and pg['eps']==1e-8 and pg['weight_decay']==0
    for name,key in zip(grads,pg['params']):
        assert int(float(opt['state'][key]['step']))==1
        for field in ['exp_avg','exp_avg_sq']:close(tn(opt['state'][key][field]),moments[name][field],1e-12,1e-9)
    trajectory=bank(folder/'validation_trajectory.npz')['raw_predictions'];h=csv(folder/'training_history.csv')
    assert trajectory.shape==(200,365) and len(h)==200 and np.isfinite(trajectory).all() and (trajectory>=0).all()
    close(h.optimizer_steps,np.arange(1,201)*9,0,0);close(h.epoch,np.arange(1,201),0,0)
    maxerr=0.
    for epoch,pred in enumerate(trajectory,1):
        m,_=scores(v['dates'],v['y_raw'],v['observed_lag1'],pred)
        m.update(epoch=epoch,timing_eligible=eligible(m,guard))
        for key,value in m.items():
            if key in h.columns:maxerr=max(maxerr,field_error(h.iloc[epoch-1][key],value))
    possible=[r for r in h.to_dict('records') if r['timing_eligible']]
    te=min(possible,key=rank)['epoch'] if possible else None;re=int(h.rmse_all.argmin())+1
    assert fit['rmse_epoch']==re and fit['timing_epoch']==te
    forwarderr=batcherr=0.
    for policy,epoch in [('rmse_selected',re),('timing_selected',te),('fixed200',200)]:
        if epoch is None:
            assert js(folder/policy/'not_eligible.json')['reason']=='no epoch met frozen guards'
            assert not (folder/policy/'model.pt').exists();continue
        checkpoint=cp(folder/policy/'model.pt')
        assert checkpoint['epoch']==epoch and checkpoint['seed']==seed and checkpoint['arm']==arm
        assert checkpoint['training_end']=='2021-02-21' and checkpoint['validation_end']=='2022-02-28'
        assert checkpoint['feature_names']==ref['feature_names'] and len(checkpoint['feature_names'])==46
        close(tn(checkpoint['X_mean']),a['X_mean'],0,0);close(tn(checkpoint['X_scale']),a['X_scale'],0,0)
        state=checkpoint['model_state'];_,raw,_=gm.vjp(vx,state,np.zeros(len(vx)))
        forwarderr=max(forwarderr,close(raw,trajectory[epoch-1],1e-10,1e-12))
        for st in checkpoint['optimizer_state']['state'].values():assert int(float(st['step']))==9*epoch
        f=csv(folder/policy/'predictions.csv')
        close(f.predicted_pm25,trajectory[epoch-1],0,0);close(f.observed_pm25,v['y_raw'],0,0);close(f.observed_lag1,v['observed_lag1'],0,0)
        np.testing.assert_array_equal(f.date.to_numpy(str),v['dates'])
        _,one,_=gm.vjp(vx[:1],state,np.zeros(1))
        perturbed=vx.copy();perturbed[1:]=perturbed[1:]*100+100
        _,disturbed,_=gm.vjp(perturbed,state,np.zeros(len(vx)))
        batcherr=max(batcherr,close(one,raw[:1],1e-10,1e-12),close(disturbed[:1],raw[:1],1e-10,1e-12))
    return dict(seed=seed,arm=arm,passed=True,objective_error=objerr,gradient_error=graderr,
        first_Adam_update_error=updateerr,all200_metric_error=maxerr,checkpoint_forward_error=forwarderr,
        pointwise_future_row_independence_error=batcherr,timing_epoch=te,rmse_epoch=re)


def intervals(mask):
    mask=np.asarray(mask,bool)
    return list(zip(np.flatnonzero(mask&~np.r_[False,mask[:-1]]).tolist(),np.flatnonzero(mask&~np.r_[mask[1:],False]).tolist()))


def detection_diagnostics(dates,y,pred,event_rows,seed,arm,policy,reused):
    high=y>75;ph=pred>75;tp=int(np.sum(high&ph));fn=int(np.sum(high&~ph));fp=int(np.sum(~high&ph));tn_=int(np.sum(~high&~ph))
    true=intervals(high);forecast=intervals(ph);merges=[]
    detectable=peak_detectable=0
    for r,(lo,hi) in zip(event_rows,true):
        if not r['matched']:
            detectable+=int(ph[lo:hi+1].any())
            peak=lo+int(np.argmax(y[lo:hi+1]));peak_detectable+=int(ph[peak])
    for j,(lo,hi) in enumerate(forecast):
        overlap=[i for i,(tl,th) in enumerate(true) if hi>=tl and lo<=th]
        if len(overlap)<2:continue
        first=true[overlap[0]][1];last=true[overlap[-1]][0]
        bridges=int(np.sum(~high[first:last+1]))
        merges.append(dict(seed=seed,arm=arm,policy=policy,reused=reused,predicted_event_id=j,
            predicted_start=str(dates[lo]),predicted_end=str(dates[hi]),
            strict_true_event_ids=','.join(map(str,overlap)),n_strict_true_events=len(overlap),ordinary_bridge_days=bridges))
    p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.
    summary=dict(seed=seed,arm=arm,policy=policy,reused=reused,TP=tp,FN=fn,FP=fp,TN=tn_,
        precision=p,recall=r,F1=2*p*r/(p+r) if p+r else 0.,
        n_detectable_but_unmatched=detectable,n_peak_detected_but_unmatched=peak_detectable,
        n_merged_predicted_runs=len(merges),n_merged_true_event_links=sum(q['n_strict_true_events']-1 for q in merges),
        ordinary_bridge_days=sum(q['ordinary_bridge_days'] for q in merges))
    assert tp+fn==39 and tp+fn+fp+tn_==365
    return summary,merges


def check_decision(t,ready):
    decision=js(OUT/'screening_decision.json');assert decision['primary']=='J_joint' and decision['matched_control']=='D_mse'
    selected=t[t.policy.eq('timing_selected')];improved=[];solved=[]
    for row in decision['results']:
        c=selected[selected.seed.eq(row['seed'])&selected.arm.eq('D_mse')]
        q=selected[selected.seed.eq(row['seed'])&selected.arm.eq('J_joint')]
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
        improved.append(ok);solved.append(done)
    assert decision['timing_improved_all_three']==all(improved)==ready['timing_improved_all_three']
    assert decision['lag_solved_all_three']==all(solved)==ready['lag_solved_all_three']


def main():
    torch.set_num_threads(1)
    torch.optim.Adam.step=lambda *args,**kw:(_ for _ in ()).throw(AssertionError('No optimizer steps in audit'))
    for name in ['audit_peak_window_timing_20261018.py','audit_seasonal_pilot_20261017.py','check_peak_delta_math_20261018.py','window_timing_loss_20261018.py']:track(ROOT/name)
    ready=js(OUT/'run_complete.json');assert ready['completed'] and ready['actual_new_predictor_fits']==9 and ready['new_GAN_fits']==0
    protocol=js(OUT/'protocol_before_training.json')['protocol']
    assert protocol['arms']==ARMS and protocol['primary']=='J_joint' and protocol['alpha']==.5 and protocol['gamma']==.01
    assert protocol['training_end']=='2021-02-21' and protocol['numeric_cap']=='2022-02-28'
    assert js(OUT/'pretraining_check.json')['passed']
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');w=bank(OUT/'real_training_windows.npz')
    cached=verify_setup(a,v,w);g=csv(OUT/'guard_reference_A.csv').set_index('seed')
    with threadpool_limits(limits=1):checks=[audit_fit(s,arm,a,v,w,g.loc[s]) for s in SEEDS for arm in ARMS]
    inv=csv(OUT/'fit_inventory.csv');assert len(inv)==9 and inv.actual_new_fits.sum()==9
    assert set(zip(inv.seed,inv.arm))=={(s,arm) for s in SEEDS for arm in ARMS}
    t=csv(OUT/'validation_metrics.csv');events=csv(OUT/'event_metrics.csv')
    assert len(t)==sum(2+(c['timing_epoch'] is not None) for c in checks) and len(events)==12*len(t)
    assert not t.reused.any() and ready['evaluation_rows']==len(t)
    combined=pd.concat([cached,t],ignore_index=True);diagnostics=[];merges=[];error=0.
    for r in combined.itertuples():
        f=csv(r.prediction_path);assert f.date.tolist()==v['dates'].tolist()
        close(f.observed_pm25,v['y_raw'],0,0);close(f.observed_lag1,v['observed_lag1'],0,0)
        pred=f.predicted_pm25.to_numpy(float);m,rows=scores(v['dates'],v['y_raw'],v['observed_lag1'],pred)
        for key,value in m.items():
            if hasattr(r,key):error=max(error,field_error(getattr(r,key),value))
        if not r.reused:
            actual=events[events.seed.eq(r.seed)&events.arm.eq(r.arm)&events.policy.eq(r.policy)].sort_values('event_id')
            assert len(actual)==12
            for (_,actualrow),expected in zip(actual.iterrows(),rows):
                for key,value in expected.items():error=max(error,field_error(actualrow[key],value))
        summary,merged=detection_diagnostics(v['dates'],v['y_raw'],pred,rows,r.seed,r.arm,r.policy,bool(r.reused))
        diagnostics.append(summary);merges.extend(merged)
    check_decision(combined,ready)
    frozen=js(OUT/'source_hashes.json')
    for p,h in frozen.items():assert sha(track(p))==h,p
    for p,h in SOURCES.items():assert sha(p)==h,p
    if REVIEW.exists():raise FileExistsError('No overwrite of audit outputs')
    REVIEW.mkdir(parents=True)
    pd.DataFrame(diagnostics).to_csv(REVIEW/'independent_daily_detection.csv',index=False)
    pd.DataFrame(merges).to_csv(REVIEW/'independent_merged_predicted_runs.csv',index=False)
    result=dict(verified=True,new_predictor_fits=9,new_GAN_fits=0,audit_fits=0,audit_optimizer_steps=0,
        real_windows=129,unique_window_dates=583,window_positions=645,
        first_complete_objective_gradient_and_Adam_independently_verified=True,
        all200_selection_metrics_independently_recomputed=True,checkpoint_feature_count=46,
        cached_control_rows=len(cached),cached_control_fits_repeated=0,evaluation_rows=len(t),event_rows=len(events),
        combined_diagnostic_rows=len(diagnostics),merged_run_rows=len(merges),event_and_summary_error=error,
        inference_future_row_independence_checked=True,no_synthetic_chronology=True,
        old_pools_initialization_orders_and_data_byte_identical=True,
        maximum_numeric_date='2022-02-28',raw_source_rows_parsed=0,no_outer_evaluation=True,
        primary_solved=ready['lag_solved_all_three'],source_files_unchanged=True,checks=checks)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:v for k,v in result.items() if k!='checks'}
    receipt.update(sources_checked=len(SOURCES),auditor_sha256=sha(__file__),integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
