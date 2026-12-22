"""Independent zero-fit context, NumPy/Adam, selection and event audit.

This module imports no new training runner or prediction model. It reuses the
already audited NumPy convolution/VJP and independent event implementation.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import hashlib
import audit_sequence_context_20261018 as oldaudit
import sequence_context_math_20261018 as gm
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/synchronous_state_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'
REVIEW=ROOT/'diagnostics/synchronous_state_review_20261018'
ARMS={'S_pool':'pooled','S_order':'ordered'}
SEEDS=[42,2026,3407]
SOURCES={}
close,tn,scores,eligible,rank,field_error=oldaudit.close,oldaudit.tn,oldaudit.scores,oldaudit.eligible,oldaudit.rank,oldaudit.field_error


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def cp(p):return torch.load(track(p),map_location='cpu',weights_only=False)
def write(p,v):
    p=Path(p)
    assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def setup():
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');w=bank(OUT/'context_build_witness.npz')
    r=js(OUT/'training_reference.json')['reference']
    original_witness=bank(OLD/'context_build_witness.npz')
    for key in ['prefix_dates','prefix_env','prefix_pm','validation_ids','env_mean','env_scale','y_min','y_span']:
        if key=='prefix_dates':np.testing.assert_array_equal(w[key],original_witness[key])
        else:close(w[key],original_witness[key],0,0)
    np.testing.assert_array_equal(a['dates'],pd.date_range('2015-03-08','2021-02-21').strftime('%Y-%m-%d'))
    np.testing.assert_array_equal(v['dates'],pd.date_range('2021-03-01','2022-02-28').strftime('%Y-%m-%d'))
    assert w['prefix_dates'][-1]=='2022-02-28' and len(w['prefix_dates'])==2557
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv']:
        assert sha(track(OUT/name))==sha(track(OLD/name))
    close(a['X_normalized'],(a['X_raw']-a['X_mean'])/a['X_scale'],1e-12,1e-12)
    contexts={}
    for label,ids in [('train',a['endpoint_ids']),('validation',w['validation_ids'])]:
        hist=ids[:,None]+np.arange(-7,0)
        close(w[label+'_env_ids'],hist,0,0);close(w[label+'_pm_ids'],hist,0,0)
        assert (hist<ids[:,None]).all()
        c=np.concatenate([((w['prefix_env'][hist]-a['X_mean'][:20])/a['X_scale'][:20]).transpose(0,2,1),
                          ((w['prefix_pm'][hist]-r['y_min'])/r['y_span'])[:,None,:]],axis=1)
        context=bank(OUT/f'{label}_context.npz');close(c,context['normalized21'],0,0)
        for mode,values in oldaudit.modes(c).items():close(context[mode],values,0,0)
        target=a if label=='train' else v
        close(w['prefix_pm'][ids],target['y_raw'],0,0)
        close(w['prefix_env'][ids],target['X_raw'][:,:20],0,0)
        close(w['prefix_pm'][hist[:,-1]],target['X_raw'][:,20],0,0)
        contexts[label]=context
    for seed in SEEDS:
        for name in ['predictor_initial.pt','training_plan.npz']:
            assert sha(track(OUT/f'shared/seed_{seed}'/name))==sha(track(OLD/f'shared/seed_{seed}'/name))
        assert sha(track(OUT/f'generation/seed_{seed}/accepted.npz'))==sha(track(OLD/f'generation/seed_{seed}/accepted.npz'))
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')
        assert aux['X_raw'].shape==(109,46)
        normal=contexts['train']['normalized21'][aux['source_positions']]
        close(normal,ac['normalized21'],0,0)
        for mode,values in oldaudit.modes(normal).items():close(ac[mode],values,0,0)
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
        for kind,n in [('real',2178),('aux',109)]:
            close(np.sort(plan[kind+'_orders'],axis=1),np.broadcast_to(np.arange(n),(200,n)),0,0)
    cached=csv(OUT/'cached_controls.csv');original=csv(OLD/'validation_metrics.csv')
    original=original[original.arm.isin(['P_pool','O_order'])].reset_index(drop=True)
    pd.testing.assert_frame_equal(cached.drop(columns='reused').reset_index(drop=True),original.drop(columns='reused',errors='ignore'),check_exact=True,check_dtype=False)
    assert cached.reused.all()
    return a,v,contexts,cached


def fit_check(seed,arm,a,v,contexts,guard):
    mode=ARMS[arm];folder=OUT/f'predictor/seed_{seed}/arm_{arm}'
    fit=js(folder/'fit_audit.json');assert fit['epochs']==200 and fit['optimizer_steps']==1800 and fit['trainable_parameters']==8961
    assert fit['context_mode']==mode and fit['actual_new_fits']==1 and fit['pointwise_batch_invariance_checked']
    init=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt');plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
    aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')[mode]
    r=js(OUT/'training_reference.json')['reference']
    x=a['X_normalized'];cx=contexts['train'][mode];vc=contexts['validation'][mode]
    ax=(aux['X_raw']-a['X_mean'])/a['X_scale'];ay=(aux['y_raw']-r['y_min'])/r['y_span']
    vx=(v['X_raw']-a['X_mean'])/a['X_scale']
    errors=dict(objective=0.,gradient=0.,Adam_update=0.,Adam_moment=0.,all200_metrics=0.,checkpoint_forward=0.)
    previous=None
    for step in [1,2]:
        w=cp(folder/f'update_{step}_witness.pt');state=w['before']
        expected=init if step==1 else previous['after']
        for n in state:close(tn(state[n]),tn(expected[n]),0,0)
        if step==1:assert not w['optimizer_before']['state']
        else:
            for key,st in w['optimizer_before']['state'].items():
                for name in ['step','exp_avg','exp_avg_sq']:close(tn(st[name]),tn(previous['optimizer_after']['state'][key][name]),0,0)
        ids=plan['real_orders'][0,(step-1)*256:step*256];ai=np.array_split(plan['aux_orders'][0],9)[step-1]
        close(w['real_ids'],ids,0,0);close(w['aux_ids'],ai,0,0)
        arrays=[x[ids],cx[ids],a['y_normalized'][ids],ax[ai],ac[ai],ay[ai]]
        for name,val in zip(['real_X','real_context','real_y','aux_X','aux_context','aux_y'],arrays):close(tn(w[name]),val,0,0)
        target=np.r_[arrays[2],arrays[5]];weight=np.r_[np.ones(len(ids)),np.full(len(ai),.1)]
        loss,_,_,grads=gm.positive_forward_gradient(np.concatenate([arrays[0],arrays[3]]),np.concatenate([arrays[1],arrays[4]]),target,weight,state)
        errors['objective']=max(errors['objective'],close(w['objective'],loss,1e-12,1e-10))
        grads={n:grads[n] for n in state if n in grads}
        update,moments=oldaudit.adam_update(state,grads,w['optimizer_before'],step)
        for name,g in grads.items():
            errors['gradient']=max(errors['gradient'],close(tn(w['gradients'][name]),g,2e-12,1e-8))
            errors['Adam_update']=max(errors['Adam_update'],close(tn(w['after'][name]),update[name],2e-11,1e-8))
        for name,key in zip(grads,w['optimizer_after']['param_groups'][0]['params']):
            st=w['optimizer_after']['state'][key];assert int(float(st['step']))==step
            for field in ['exp_avg','exp_avg_sq']:
                errors['Adam_moment']=max(errors['Adam_moment'],close(tn(st[field]),moments[name][field],1e-12,1e-8))
        assert np.max(abs(grads['layers.0.weight'][:,20:26]))>0
        if step==2:assert max(np.max(abs(grads[n])) for n in ['conv_a.weight','conv_b.weight'])>0
        previous=w
    tr=bank(folder/'validation_trajectory.npz')['raw_predictions'];h=csv(folder/'training_history.csv')
    assert tr.shape==(200,365) and len(h)==200 and np.isfinite(tr).all() and (tr>=0).all()
    assert h.optimizer_steps.tolist()==list(range(9,1801,9))
    for epoch,pred in enumerate(tr,1):
        m,_=scores(v['dates'],v['y_raw'],v['observed_lag1'],pred);m.update(epoch=epoch,timing_eligible=eligible(m,guard))
        for key,value in m.items():
            if key in h.columns:errors['all200_metrics']=max(errors['all200_metrics'],field_error(h.iloc[epoch-1][key],value))
    possible=[r for r in h.to_dict('records') if r['timing_eligible']]
    te=min(possible,key=rank)['epoch'] if possible else None;re=int(h.rmse_all.argmin())+1
    assert fit['rmse_epoch']==re and fit['timing_epoch']==te
    count=0
    for policy,epoch in [('rmse_selected',re),('timing_selected',te),('fixed200',200)]:
        if epoch is None:
            assert js(folder/policy/'not_eligible.json')['reason']=='no epoch met unchanged guards'
            assert not (folder/policy/'model.pt').exists();continue
        saved=cp(folder/policy/'model.pt');count+=1
        assert saved['epoch']==epoch and saved['seed']==seed and saved['arm']==arm and saved['context_mode']==mode
        assert saved['training_end']=='2021-02-21' and saved['validation_end']=='2022-02-28'
        assert saved['history_calendar_rule']=='ENV and PM both t-7..t-1; no synthetic history rewrite'
        close(tn(saved['X_mean']),a['X_mean'],0,0);close(tn(saved['X_scale']),a['X_scale'],0,0)
        _,raw,_=gm.vjp(vx,vc,saved['model_state'],np.zeros(365))
        errors['checkpoint_forward']=max(errors['checkpoint_forward'],close(raw,tr[epoch-1],1e-10,1e-12))
        f=csv(folder/policy/'predictions.csv')
        assert f.date.tolist()==v['dates'].tolist()
        close(f.observed_pm25,v['y_raw'],0,0);close(f.observed_lag1,v['observed_lag1'],0,0);close(f.predicted_pm25,tr[epoch-1],0,0)
        for st in saved['optimizer_state']['state'].values():assert int(float(st['step']))==epoch*9
    return dict(seed=seed,arm=arm,passed=True,checkpoints=count,rmse_epoch=re,timing_epoch=te,errors=errors)


def decision_check(t,d):
    outcomes=[];solved=[]
    for row in d['results']:
        c=t[t.seed.eq(row['seed'])&t.arm.eq(d['control'])&t.policy.eq(d['policy'])]
        q=t[t.seed.eq(row['seed'])&t.arm.eq(d['primary'])&t.policy.eq(d['policy'])]
        if c.empty or q.empty:
            assert not row['qualified'] and not row['improved'] and not row['solved'];outcomes.append(False);solved.append(False);continue
        c,q=c.iloc[0],q.iloc[0]
        req=dict(weighted_lag_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            high_guard=q.rmse_high<=1.1*c.rmse_high,amplitude_guard=q.event_peak_amplitude_rmse<=1.1*c.event_peak_amplitude_rmse)
        if d['control']=='P_pool':req.update(all_RMSE_not_more=q.rmse_all<=c.rmse_all,high_RMSE_not_more=q.rmse_high<=c.rmse_high,ordinary_RMSE_not_more=q.rmse_clean<=c.rmse_clean)
        ok=all(req.values());done=bool(ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        assert row['requirements']==req and row['improved']==ok and row['solved']==done
        outcomes.append(ok);solved.append(done)
    assert d['improved_all_three']==all(outcomes) and d['solved_all_three']==all(solved)


def main():
    assert not REVIEW.exists(),'Never overwrite a completed audit.'
    torch.set_num_threads(1)
    torch.optim.Adam.step=lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('No optimizer steps in audit'))
    complete=js(OUT/'run_complete.json');assert complete['completed'] and complete['actual_new_predictor_fits']==6 and complete['new_GAN_fits']==0
    recovery=js(OUT/'completion_log_recovery.json')
    assert recovery['recovered'] and recovery['original_training_process_exit_code']==1
    assert recovery['new_model_fits']==recovery['optimizer_steps']==recovery['checkpoints_modified']==recovery['predictions_modified']==0
    assert recovery['run_complete_sha256']==sha(OUT/'run_complete.json')
    assert recovery['recovery_script_sha256']==sha(track(ROOT/'recover_synchronous_completion_log_20261018.py'))
    protocol=js(OUT/'protocol_before_training.json')['protocol'];assert protocol['arms']==ARMS and protocol['primary']=='S_order'
    pre=js(OUT/'pretraining_check.json');assert pre['passed'] and pre['optimizer_steps']==0
    started=js(OUT/'training_started.json');assert started['protocol_sha256']==sha(OUT/'protocol_before_training.json')
    a,v,contexts,cached=setup();guards=csv(OUT/'guard_reference_A.csv').set_index('seed')
    with threadpool_limits(limits=1):checks=[fit_check(s,arm,a,v,contexts,guards.loc[s]) for s in SEEDS for arm in ARMS]
    inv=csv(OUT/'fit_inventory.csv');assert len(inv)==6 and inv.actual_new_fits.sum()==6
    new=csv(OUT/'validation_metrics.csv');events=csv(OUT/'event_metrics.csv')
    assert len(new)==sum(c['checkpoints'] for c in checks) and len(events)==12*len(new)
    t=pd.concat([cached,new],ignore_index=True);daily=[];merges=[];metric_error=0.
    for row in t.itertuples():
        f=csv(row.prediction_path);assert f.date.tolist()==v['dates'].tolist()
        close(f.observed_pm25,v['y_raw'],0,0);close(f.observed_lag1,v['observed_lag1'],0,0)
        m,ev=scores(v['dates'],v['y_raw'],v['observed_lag1'],f.predicted_pm25.to_numpy(float))
        for key,value in m.items():
            if hasattr(row,key):metric_error=max(metric_error,field_error(getattr(row,key),value))
        if not row.reused:
            actual=events[events.seed.eq(row.seed)&events.arm.eq(row.arm)&events.policy.eq(row.policy)].sort_values('event_id')
            assert len(actual)==12
            for (_,rr),expected in zip(actual.iterrows(),ev):
                for key,val in expected.items():metric_error=max(metric_error,field_error(rr[key],val))
        d,mm=oldaudit.prior.detection_diagnostics(v['dates'],v['y_raw'],f.predicted_pm25.to_numpy(float),ev,row.seed,row.arm,row.policy,bool(row.reused))
        daily.append(d);merges.extend(mm)
    decision=js(OUT/'screening_decision.json');decision_check(t,decision['primary']);decision_check(t,decision['practical'])
    assert decision['solved']==(decision['primary']['solved_all_three'] and decision['practical']['solved_all_three'])==complete['lag_solved_all_three']
    for path,h in js(OUT/'source_hashes.json').items():assert sha(track(path))==h,path
    legacy=js(OUT/'legacy_protection_hashes.json')
    for path,h in legacy.items():assert sha(path)==h,path
    for name in ['audit_synchronous_state_20261018.py','audit_sequence_context_20261018.py','audit_peak_window_timing_20261018.py',
                 'audit_seasonal_pilot_20261017.py','sequence_context_math_20261018.py']:track(ROOT/name)
    REVIEW.mkdir(parents=True)
    pd.DataFrame(daily).to_csv(REVIEW/'independent_daily_detection.csv',index=False)
    mergecols=['seed','arm','policy','reused','predicted_event_id','predicted_start','predicted_end','strict_true_event_ids','n_strict_true_events','ordinary_bridge_days']
    pd.DataFrame(merges,columns=mergecols).to_csv(REVIEW/'independent_merged_predicted_runs.csv',index=False)
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),new_predictor_fits=6,new_GAN_fits=0,
        audit_fits=0,audit_optimizer_steps=0,raw_numeric_files_parsed=0,maximum_numeric_date='2022-02-28',no_outer_evaluation=True,
        all_context_dates_and_values_rebuilt=True,full_PM_input_gradients_verified=True,synthetic_history_rewrites=0,
        first_two_updates_gradients_Adam_and_moments_verified=True,all200_epoch_metrics_and_selection_recomputed=True,
        evaluation_rows=len(new),combined_evaluation_rows=len(t),event_rows=len(events),daily_rows=len(daily),
        metric_error=metric_error,cached_control_fits_repeated=0,legacy_files_unchanged=len(legacy),
        primary_solved=complete['lag_solved_all_three'],adopted=False,completion_log_recovered_without_refit=True,checks=checks)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:v for k,v in result.items() if k!='checks'}
    receipt.update(auditor_sha256=sha(__file__),integrity_sha256=sha(REVIEW/'integrity_audit.json'),sources_verified=len(SOURCES))
    write(REVIEW/'audit_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
