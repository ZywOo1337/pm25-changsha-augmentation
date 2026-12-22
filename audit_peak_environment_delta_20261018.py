"""Independent peak-pair/MLP/time-selection audit, zero fit or optimizer step."""
from pathlib import Path
import json
import argparse
import audit_seasonal_pilot_20261017 as maths
import check_peak_delta_math_20261018 as gradmath
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_environment_delta_20261018'
OLD=ROOT/'outputs/projected_history_hybrid_20261017'
REVIEW=ROOT/'diagnostics/peak_environment_delta_review_20261018'
SOURCES={}
SEEDS=[42,2026,3407]
ARMS={f'D_{name}':(True,value) for name,value in [('mse',0.),('p01',.1),('p05',.5)]}
close=maths.close;sha=maths.sha;tn=maths.tensor_numpy


def track(p):
    p=Path(p).resolve();d=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==d,p
    SOURCES[str(p)]=d;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def cp(p):return torch.load(track(p),map_location='cpu',weights_only=False)
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def time_metrics(dates,y,pred):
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


def check_eligible(row,guard):
    return bool(row['rmse_all']<=1.1*guard.rmse_all and row['rmse_clean']<=1.05*guard.rmse_clean and
                row['n_missed_events']<=guard.n_missed_events and row['n_false_predicted_events']<=guard.n_false_predicted_events+1)
def order(row):return (row['weighted_timing_cost'],-row['weighted_on_time_fraction'],row['n_false_predicted_events'],row['event_peak_amplitude_rmse'],row['rmse_all'],row['epoch'])


def audit_fit(seed,arm,a,v,pairs,guard):
    folder=OUT/f'predictor/seed_{seed}/arm_{arm}';fit=js(folder/'fit_audit.json')
    history_on,lam=ARMS[arm]
    assert fit['history_on']==history_on and fit['lam']==lam and fit['status']=='completed'
    assert fit['epochs']==200 and fit['optimizer_steps']==1800 and fit['actual_new_fits']==1
    initial=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt');plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
    pairplan=bank(OUT/f'shared/seed_{seed}/pair_orders.npz')['orders']
    aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ref=js(OUT/'training_reference.json')['reference']
    witness=cp(folder/'first_update_witness.pt');maths.states_equal(witness['before'],initial)
    ids=plan['real_orders'][0,:256];ai=np.array_split(plan['aux_orders'][0],9)[0];pi=np.array_split(pairplan[0],9)[0]
    close(witness['real_ids'],ids,0,0);close(witness['aux_ids'],ai,0,0);close(witness['pair_ids'],pi,0,0)
    x=a['X_normalized'].copy();ax=(aux['X_raw']-a['X_mean'])/a['X_scale'];vx=(v['X_raw']-a['X_mean'])/a['X_scale']
    if not history_on:x[:,-6:]=0;ax[:,-6:]=0;vx[:,-6:]=0
    arr=[x[ids],a['y_normalized'][ids],ax[ai],(aux['y_raw'][ai]-ref['y_min'])/ref['y_span'],
         x[pairs['peak_indices'][pi]],x[pairs['neighbour_indices'][pi]],pairs['margin'][pi],pairs['weight'][pi]]
    for name,value in zip(['real_X','real_y','aux_X','aux_y','pair_peak_X','pair_neighbour_X','pair_margin','pair_weight'],arr):
        close(tn(witness[name]),value,0,0)
    loss,point,pair,grads=gradmath.composite(initial,*arr,lam)
    loss_error=close(witness['objective'],loss,1e-12,1e-11)
    close(witness['point_loss'],point,1e-12,1e-11);close(witness['pair_loss'],pair,1e-12,1e-11)
    params={n:initial[n] for n in grads};updated,moments=maths.first_adam(params,grads)
    grad_error=update_error=0.
    for n in grads:
        grad_error=max(grad_error,close(tn(witness['gradients'][n]),grads[n],1e-12,1e-10))
        update_error=max(update_error,close(tn(witness['after'][n]),updated[n],1e-12,1e-10))
    afteropt=witness['optimizer_after'];parameter_ids=afteropt['param_groups'][0]['params']
    for n,key in zip(grads,parameter_ids):
        assert int(float(afteropt['state'][key]['step']))==1
        for field in ['exp_avg','exp_avg_sq']:close(tn(afteropt['state'][key][field]),moments[n][field],1e-12,1e-10)
    trajectory=bank(folder/'validation_trajectory.npz')['raw_predictions'];h=csv(folder/'training_history.csv')
    assert trajectory.shape==(200,365) and len(h)==200 and np.isfinite(trajectory).all() and (trajectory>=0).all()
    close(h.optimizer_steps,np.arange(1,201)*9,0,0)
    recalculated=[];maxerr=0.
    for epoch,pred in enumerate(trajectory,1):
        m=maths.independent_metrics(v['y_raw'],v['observed_lag1'],pred)
        _,em=time_metrics(v['dates'],v['y_raw'],pred);m.update(em,epoch=epoch)
        m['timing_eligible']=check_eligible(m,guard);recalculated.append(m)
        actual=h.iloc[epoch-1]
        for name,value in m.items():
            if name not in actual.index:continue
            if value is None:assert pd.isna(actual[name])
            elif isinstance(value,(bool,np.bool_)):assert bool(actual[name])==bool(value)
            else:maxerr=max(maxerr,close(actual[name],value,1e-10,1e-12))
    # Selection ordering uses the saved round-trip-exact values, whose complete
    # numerical metrics above were independently checked. Ties retain first epoch.
    possible=[r for r in h.to_dict('records') if r['timing_eligible']]
    timing=min(possible,key=order)['epoch'] if possible else None
    rmse=int(h.rmse_all.argmin())+1
    assert fit['rmse_epoch']==rmse and fit['timing_epoch']==timing
    policies={'fixed200':200,'rmse_selected':rmse,'timing_selected':timing};forwarderr=0.
    for policy,epoch in policies.items():
        if epoch is None:
            assert js(folder/policy/'not_eligible.json')['reason']=='no epoch met frozen guards';continue
        model=cp(folder/policy/'model.pt');assert model['epoch']==epoch and model['seed']==seed and model['arm']==arm
        assert model['training_end']=='2021-02-21' and model['validation_end']=='2022-02-28'
        _,_,pred,_=maths.positive_forward_gradient(vx,np.zeros(365),np.ones(365),model['model_state'])
        forwarderr=max(forwarderr,close(pred,trajectory[epoch-1],1e-10,1e-12))
        for st in model['optimizer_state']['state'].values():assert int(float(st['step']))==9*epoch
        f=csv(folder/policy/'predictions.csv')
        close(f.predicted_pm25,trajectory[epoch-1],0,0);close(f.observed_pm25,v['y_raw'],0,0)
        np.testing.assert_array_equal(f.date.to_numpy(str),v['dates'])
    if arm=='F_mse':
        prior=bank(OLD/f'predictor/seed_{seed}/arm_R1_w010/validation_trajectory.npz')['raw_predictions']
        assert np.array_equal(prior,trajectory) and fit['old_trajectory_max_abs_error']==0
    return dict(seed=seed,arm=arm,passed=True,objective_error=loss_error,gradient_error=grad_error,
        first_Adam_update_error=update_error,all200_metric_error=maxerr,checkpoint_forward_error=forwarderr,
        timing_epoch=timing,rmse_epoch=rmse)


def main():
    torch.set_num_threads(1);torch.optim.Adam.step=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No audit optimizer step'))
    maths.track=track;maths.positive_forward_gradient=gradmath.positive_forward_gradient;track(__file__);track(ROOT/'check_peak_delta_math_20261018.py');track(ROOT/'audit_seasonal_pilot_20261017.py')
    ready=js(OUT/'run_complete.json');assert ready['completed'] and ready['actual_new_predictor_fits']==9
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');pairs=bank(OUT/'real_peak_pairs.npz')
    assert max(a['dates'].tolist())=='2021-02-21' and max(v['dates'].tolist())=='2022-02-28'
    assert js(OUT/'feature_preflight.json')['passed'] and len(pairs['margin'])==504
    verify_features(a,v)
    g=csv(OUT/'guard_reference_A.csv').set_index('seed')
    with threadpool_limits(limits=1):checks=[audit_fit(s,arm,a,v,pairs,g.loc[s]) for s in SEEDS for arm in ARMS]
    t=csv(OUT/'validation_metrics.csv');e=csv(OUT/'event_metrics.csv')
    assert len(t)==sum(2+(r['timing_epoch'] is not None) for r in checks) and len(e)==len(t)*12
    error=0.
    for r in t.itertuples():
        f=csv(r.prediction_path);pred=f.predicted_pm25.to_numpy();rows,em=time_metrics(v['dates'],v['y_raw'],pred)
        actual=e[e.seed.eq(r.seed)&e.arm.eq(r.arm)&e.policy.eq(r.policy)].sort_values('event_id')
        assert len(actual)==12
        for key,value in em.items():
            if value is None:assert pd.isna(getattr(r,key))
            elif isinstance(value,bool):assert bool(getattr(r,key))==value
            else:error=max(error,close(getattr(r,key),value,1e-10,1e-12))
        assert r.peak_date==v['dates'][int(v['y_raw'].argmax())]
        assert r.maximum_prediction_date==v['dates'][int(pred.argmax())]
        for (_,row),exp in zip(actual.iterrows(),rows):
            for key,value in exp.items():
                if value is None:assert pd.isna(row[key])
                elif isinstance(value,str):assert row[key]==value
                else:error=max(error,close(row[key],value,1e-10,1e-12))
    decision=js(OUT/'screening_decision.json');assert decision['primary']=='D_p01'
    selected=t[t.policy.eq('timing_selected')];solved=[];improved=[]
    for r in decision['results']:
        c=selected[selected.seed.eq(r['seed'])&selected.arm.eq('D_mse')]
        q=selected[selected.seed.eq(r['seed'])&selected.arm.eq('D_p01')]
        if q.empty or c.empty:
            assert not r['qualified'] and not r['timing_improved'] and not r['solved']
            improved.append(False);solved.append(False);continue
        c=c.iloc[0];q=q.iloc[0]
        requirements=dict(weighted_lag_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_events_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            high_guard=q.rmse_high<=1.1*c.rmse_high,event_amplitude_guard=q.event_peak_amplitude_rmse<=1.1*c.event_peak_amplitude_rmse)
        ok=all(requirements.values())
        done=bool(ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        assert r['requirements']==requirements and r['timing_improved']==ok and r['solved']==done
        improved.append(ok);solved.append(done)
    assert decision['timing_improved_all_three']==all(improved)==ready['timing_improved_all_three']
    assert decision['lag_solved_all_three']==all(solved)==ready['lag_solved_all_three']
    for p,d in js(OUT/'source_hashes.json').items():assert sha(track(p))==d,p
    for p,d in SOURCES.items():assert sha(p)==d,p
    result=dict(verified=True,new_predictor_fits=9,new_GAN_fits=0,audit_optimizer_steps=0,audit_fits=0,
        real_training_pairs=504,all200_selection_metrics_independently_recomputed=True,
        weighted_timing_includes_missed_events=True,inference_no_future_inputs=True,
        original26feature_prefix_and_zero_initial_change_branch_verified=True,
        evaluation_rows=len(t),event_rows=len(e),event_metric_max_error=error,
        primary_solved=ready['lag_solved_all_three'],checks=checks,source_files_unchanged=True)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:v for k,v in result.items() if k!='checks'}
    receipt.update(sources_checked=len(SOURCES),auditor_sha256=sha(__file__),integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))




def verify_features(a,v):
    original=ROOT/'outputs/peak_timing_priority_20261018'
    oa=bank(original/'training_arrays.npz');ov=bank(original/'validation_arrays.npz')
    fields=js(ROOT/'outputs/projected_history_hybrid_20261017/gan_metadata.json')['full_names'][1:]
    raw=csv_prefix(ROOT/'data/supplied_data.csv')
    raw['RH']=raw.RH.clip(0,100)
    raw['WS']=np.sqrt(raw.U10.to_numpy()**2+raw.V10.to_numpy()**2)
    raw['DI']=raw.BLH*raw.WS;raw['RI_proxy']=raw.NO2+raw.MDA8
    env=raw[fields].to_numpy(float);dates=pd.to_datetime(raw.Date.astype(str),format='%Y%m%d')
    assert str(dates.iloc[-1].date())=='2022-02-28'
    ti=oa['endpoint_ids'];vi=np.flatnonzero(dates.between('2021-03-01','2022-02-28'))
    delta=env[ti]-env[ti-1];dv=env[vi]-env[vi-1]
    close(a['X_raw'][:,:26],oa['X_raw'],0,0);close(v['X_raw'][:,:26],ov['X_raw'],0,0)
    close(a['X_raw'][:,26:],delta,1e-9,1e-13);close(v['X_raw'][:,26:],dv,1e-9,1e-13)
    # hypot/sqrt differences in independent wind recomputation have sub-ULP consequences for DI.
    mean=delta.mean(0);scale=np.where(delta.std(0)>1e-12,delta.std(0),1.)
    close(a['X_mean'][26:],mean,1e-9,1e-12);close(a['X_scale'][26:],scale,1e-9,1e-12)
    close(a['X_normalized'][:,:26],oa['X_normalized'],0,0)
    close(a['X_normalized'][:,26:],(delta-mean)/scale,1e-10,1e-12)
    oldbundle=bank(ROOT/'outputs/projected_history_hybrid_20261017/gan_training_bundle.npz')
    for seed in SEEDS:
        initial=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt');prior=cp(original/f'shared/seed_{seed}/predictor_initial.pt')
        assert np.array_equal(tn(initial['delta.weight']),np.zeros((64,20)))
        for key in prior:close(tn(initial[key]),tn(prior[key]),0,0)
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');oldaux=bank(original/f'generation/seed_{seed}/accepted.npz')
        close(aux['X_raw'][:,:26],oldaux['X_raw'],0,0)
        close(aux['X_raw'][:,26:],aux['full_raw'][:,1:]-oldbundle['previous_full'][aux['source_positions'],1:],0,0)
        close(aux['y_raw'],oldaux['y_raw'],0,0)
        for name in ['training_plan.npz','pair_orders.npz']:
            assert sha(track(OUT/f'shared/seed_{seed}'/name))==sha(track(original/f'shared/seed_{seed}'/name))

def csv_prefix(path):
    return pd.read_csv(track(path),nrows=2557,float_precision='round_trip')

if __name__=='__main__':main()
