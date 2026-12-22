"""Independent zero-fit audit of gradient-separated real-only PM memory.

All model mathematics is reconstructed in NumPy. No training runner or model
class is imported; prepared-input checks reuse the separately frozen checker.
The auditor never fits, steps an optimizer, or reads a raw numeric source.
"""
from pathlib import Path
import json
import audit_sequence_context_20261018 as previous
import check_innovation_memory_20261018 as precheck
import innovation_memory_math_20261018 as gm
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/innovation_memory_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'
REVIEW=ROOT/'diagnostics/innovation_memory_review_20261018'
SEEDS=[42,2026,3407]
ARMS={'L_level':dict(target='level',detach_memory=True),
    'R_delta':dict(target='delta',detach_memory=True),'J_joint':dict(target='delta',detach_memory=False)}
ENCODER=['conv_a.weight','conv_a.bias','conv_b.weight','conv_b.bias']
SOURCES={}
close,sha,tn=previous.close,previous.sha,previous.tn
scores,eligible,rank,field_error=previous.scores,previous.eligible,previous.rank,previous.field_error

def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def cp(p):return torch.load(track(p),map_location='cpu',weights_only=False)
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def composite(state,rx,rc,ry,ax,ac,ay,target,cfg):
    x=np.concatenate([rx,ax]);c=np.concatenate([rc,ac]);truth=np.r_[ry,ay]
    weights=np.r_[np.ones(len(ry)),np.full(len(ay),.1)]
    point,_,_,point_grads=gm.positive_forward_gradient(x,c,truth,weights,state,cfg['detach_memory'])
    memory,_,memory_grads=gm.memory_forward_gradient(rc,target,state)
    total_grads={n:g+memory_grads.get(n,0.) for n,g in point_grads.items()}
    norm=lambda g:float(np.sqrt(sum(np.sum(g[n]**2) for n in ENCODER)))
    component_norms=dict(point_encoder_gradient_norm=norm(point_grads),memory_encoder_gradient_norm=norm(memory_grads),
        total_encoder_gradient_norm=norm(total_grads))
    if cfg['detach_memory']:
        for name in ENCODER:
            close(point_grads[name],np.zeros_like(point_grads[name]),0,0)
            close(total_grads[name],memory_grads[name],0,0)
    for name in ['memory_head.weight','memory_head.bias']:
        close(point_grads[name],np.zeros_like(point_grads[name]),0,0)
    close(total_grads['layers.0.weight'][:,20:26],np.zeros((64,6)),0,0)
    return dict(objective=point+memory,point_loss=point,memory_loss=memory),total_grads,component_norms

def audit_fit(seed,arm,a,v,tc,vc,mt,guard):
    folder=OUT/f'predictor/seed_{seed}/arm_{arm}';fit=js(folder/'fit_audit.json');cfg=ARMS[arm]
    for key,value in cfg.items():assert fit[key]==value
    assert fit['status']=='completed' and fit['epochs']==200 and fit['optimizer_steps']==1800 and fit['actual_new_fits']==1
    assert fit['trainable_parameters']==8978 and fit['memory_real_rows']==2178 and fit['memory_GAN_rows']==0
    assert fit['pointwise_batch_invariance_checked'] and fit['policy_PM_weights_unchanged']
    initial=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt');plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
    aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')['ordered']
    ref=js(OUT/'training_reference.json');r=ref['reference']
    x=a['X_normalized'];cx=tc['ordered'];cc=vc['ordered']
    ax=(aux['X_raw']-a['X_mean'])/a['X_scale'];ay=(aux['y_raw']-r['y_min'])/r['y_span']
    vx=(v['X_raw']-a['X_mean'])/a['X_scale']
    errors=dict(objective=0.,gradient=0.,Adam_update=0.,Adam_moment=0.);witness_components=[];prev=None
    for step in [1,2]:
        w=cp(folder/f'update_{step}_witness.pt');state=w['before']
        if step==1:previous.prior.maths.states_equal(state,initial);assert not w['optimizer_before']['state']
        else:
            previous.prior.maths.states_equal(state,prev['after'])
            assert set(w['optimizer_before']['state'])==set(prev['optimizer_after']['state'])
            for key,st in w['optimizer_before']['state'].items():
                for name in ['step','exp_avg','exp_avg_sq']:close(tn(st[name]),tn(prev['optimizer_after']['state'][key][name]),0,0)
        ids=plan['real_orders'][0,(step-1)*256:step*256];ai=np.array_split(plan['aux_orders'][0],9)[step-1]
        close(tn(w['real_ids']),ids,0,0);close(tn(w['aux_ids']),ai,0,0)
        arrays=[x[ids],cx[ids],a['y_normalized'][ids],ax[ai],ac[ai],ay[ai],mt[cfg['target']][ids]]
        for name,value in zip(['real_X','real_context','real_y','aux_X','aux_context','aux_y','memory_y'],arrays):close(tn(w[name]),value,0,0)
        assert w['step']==step and w['coefficients']==cfg and w['memory_coefficient']==1.
        terms,grads,component_norms=composite(state,*arrays,cfg)
        if step==1:assert component_norms['point_encoder_gradient_norm']==0.
        elif not cfg['detach_memory']:assert component_norms['point_encoder_gradient_norm']>0.
        assert component_norms['memory_encoder_gradient_norm']>0.
        witness_components.append(dict(step=step,**component_norms))
        for name,value in terms.items():errors['objective']=max(errors['objective'],close(w[name],value,1e-12,1e-10))
        assert set(w['gradients'])==set(grads)
        order=[n for n in state if n in grads];grads={n:grads[n] for n in order}
        updated,moments=previous.adam_update(state,grads,w['optimizer_before'],step)
        for name in grads:
            errors['gradient']=max(errors['gradient'],close(tn(w['gradients'][name]),grads[name],2e-12,1e-8))
            errors['Adam_update']=max(errors['Adam_update'],close(tn(w['after'][name]),updated[name],2e-11,1e-8))
        opt=w['optimizer_after'];pg=opt['param_groups'][0]
        for name,key in zip(grads,pg['params']):
            assert int(float(opt['state'][key]['step']))==step
            for field in ['exp_avg','exp_avg_sq']:
                errors['Adam_moment']=max(errors['Adam_moment'],close(tn(opt['state'][key][field]),moments[name][field],1e-12,1e-8))
        close(tn(w['after']['layers.0.weight'])[:,20:26],tn(initial['layers.0.weight'])[:,20:26],0,0)
        prev=w
    trajectory=bank(folder/'validation_trajectory.npz')['raw_predictions'];history=csv(folder/'training_history.csv')
    assert trajectory.shape==(200,365) and len(history)==200 and np.isfinite(trajectory).all() and (trajectory>=0).all()
    close(history.optimizer_steps,np.arange(1,201)*9,0,0);close(history.epoch,np.arange(1,201),0,0)
    close(history.train_total,history.train_point+history.train_memory,1e-12,1e-10)
    metric_error=0.
    for epoch,pred in enumerate(trajectory,1):
        metrics,_=scores(v['dates'],v['y_raw'],v['observed_lag1'],pred)
        metrics.update(epoch=epoch,timing_eligible=eligible(metrics,guard))
        for name,value in metrics.items():
            if name in history.columns:metric_error=max(metric_error,field_error(history.iloc[epoch-1][name],value))
    possible=[row for row in history.to_dict('records') if row['timing_eligible']]
    te=min(possible,key=rank)['epoch'] if possible else None;re=int(history.rmse_all.argmin())+1
    assert fit['rmse_epoch']==re and fit['timing_epoch']==te
    forward_error=batch_error=0.;checkpoint_count=0;memory_diagnostics=[]
    for policy,epoch in [('rmse_selected',re),('timing_selected',te),('fixed200',200)]:
        if epoch is None:
            assert js(folder/policy/'not_eligible.json')['reason']=='no epoch met frozen guards'
            assert not (folder/policy/'model.pt').exists();continue
        checkpoint=cp(folder/policy/'model.pt');checkpoint_count+=1
        assert checkpoint['epoch']==epoch and checkpoint['seed']==seed and checkpoint['arm']==arm
        assert checkpoint['training_end']=='2021-02-21' and checkpoint['validation_end']=='2022-02-28'
        assert checkpoint['feature_names']==ref['feature_names'] and len(checkpoint['feature_names'])==46
        assert checkpoint['context_length']==7 and checkpoint['context_channels']==42 and checkpoint['context_mode']=='ordered'
        assert checkpoint['memory_target']==cfg['target'] and checkpoint['detach_memory']==cfg['detach_memory']
        assert checkpoint['policy_PM_mask']==[20,26] and checkpoint['memory_supervision']=='real_only'
        close(tn(checkpoint['X_mean']),a['X_mean'],0,0);close(tn(checkpoint['X_scale']),a['X_scale'],0,0)
        close(tn(checkpoint['context_env_mean']),a['X_mean'][:20],0,0);close(tn(checkpoint['context_env_scale']),a['X_scale'][:20],0,0)
        state=checkpoint['model_state'];_,raw,_=gm.vjp(vx,cc,state,np.zeros(len(vx)),cfg['detach_memory'])
        forward_error=max(forward_error,close(raw,trajectory[epoch-1],1e-10,1e-12))
        _,other,_=gm.vjp(vx,cc,state,np.zeros(len(vx)),not cfg['detach_memory']);close(other,raw,0,0)
        changed=vx.copy();changed[:,20:26]+=100.
        _,masked,_=gm.vjp(changed,cc,state,np.zeros(len(vx)),cfg['detach_memory']);close(masked,raw,0,0)
        close(tn(state['layers.0.weight'])[:,20:26],tn(initial['layers.0.weight'])[:,20:26],0,0)
        opt=checkpoint['optimizer_state'];pg=opt['param_groups'][0]
        for optstate in opt['state'].values():assert int(float(optstate['step']))==9*epoch
        key=pg['params'][list(grads).index('layers.0.weight')]
        for field in ['exp_avg','exp_avg_sq']:close(tn(opt['state'][key][field])[:,20:26],np.zeros((64,6)),0,0)
        if policy=='fixed200':
            ss={key:tn(value) for key,value in state.items()};enc=np.maximum(gm.sequence.causal_conv(
                np.maximum(gm.sequence.causal_conv(cc,ss['conv_a.weight'],ss['conv_a.bias'],1),0.),
                ss['conv_b.weight'],ss['conv_b.bias'],2),0.)[:,:,-1]
            diagnostics=dict(context_head_norm=np.linalg.norm(ss['context_head.weight']),memory_head_norm=np.linalg.norm(ss['memory_head.weight']),
                conv_a_displacement=np.linalg.norm(ss['conv_a.weight']-tn(initial['conv_a.weight'])),
                conv_b_displacement=np.linalg.norm(ss['conv_b.weight']-tn(initial['conv_b.weight'])),validation_last_encoding_std=enc.std(ddof=1))
            for name,value in diagnostics.items():close(fit[name],value,1e-10,1e-12)
            assert all(diagnostics[name]>0 for name in ['context_head_norm','memory_head_norm','conv_a_displacement','conv_b_displacement'])
        f=csv(folder/policy/'predictions.csv');close(f.predicted_pm25,trajectory[epoch-1],0,0)
        close(f.observed_pm25,v['y_raw'],0,0);close(f.observed_lag1,v['observed_lag1'],0,0)
        np.testing.assert_array_equal(f.date.to_numpy(str),v['dates'])
        _,single,_=gm.vjp(vx[:1],cc[:1],state,np.zeros(1),cfg['detach_memory'])
        px=vx[:2].copy();pc=cc[:2].copy();px[1:]=px[1:]*100+100;pc[1:]=pc[1:]*100+100
        _,mixed,_=gm.vjp(px,pc,state,np.zeros(2),cfg['detach_memory'])
        batch_error=max(batch_error,close(single,raw[:1],1e-10,1e-12),close(mixed[:1],raw[:1],1e-10,1e-12))
        target=(v['y_raw']-r['y_min'])/r['y_span'] if cfg['target']=='level' else (v['y_raw']-v['observed_lag1'])/r['y_span']
        memory_loss,mp,_=gm.memory_forward_gradient(cc,target,state);top=int(np.argmax(v['y_raw']))
        memory_diagnostics.append(dict(seed=seed,arm=arm,policy=policy,epoch=epoch,target=cfg['target'],
            normalized_memory_MSE=memory_loss,memory_RMSE_concentration_units=float(np.sqrt(memory_loss)*r['y_span']),
            highest_day_memory_prediction=float(mp[top]),highest_day_memory_target=float(target[top]),
            note='Different memory target semantics; descriptive only, not selection and not directly comparable across level/delta'))
    return dict(seed=seed,arm=arm,passed=True,timing_epoch=te,rmse_epoch=re,first_two_updates=errors,
        encoder_component_gradients=witness_components,all200_metric_error=metric_error,
        checkpoint_forward_error=forward_error,checkpoints=checkpoint_count,
        pointwise_future_row_independence_error=batch_error,all_checkpoint_direct_PM_columns_and_moments_unchanged=True),memory_diagnostics

def main():
    torch.set_num_threads(1)
    torch.optim.Adam.step=lambda *args,**kw:(_ for _ in ()).throw(AssertionError('No optimizer steps in audit'))
    for name in ['audit_innovation_memory_20261018.py','check_innovation_memory_20261018.py',
        'innovation_memory_math_20261018.py','sequence_context_math_20261018.py',
        'audit_sequence_context_20261018.py','audit_peak_window_timing_20261018.py',
        'audit_seasonal_pilot_20261017.py','check_peak_delta_math_20261018.py','window_timing_loss_20261018.py']:track(ROOT/name)
    ready=js(OUT/'run_complete.json');assert ready['completed'] and ready['actual_new_predictor_fits']==9 and ready['new_GAN_fits']==0
    record=js(OUT/'protocol_before_training.json');protocol=record['protocol']
    assert protocol['arms']==ARMS and protocol['primary']=='R_delta' and protocol['matched_control']=='L_level'
    assert protocol['memory_coefficient']==1. and protocol['training_end']=='2021-02-21' and protocol['numeric_cap']=='2022-02-28'
    flight=js(OUT/'pretraining_check.json');assert flight['passed'] and js(OUT/'initialization_check.json')['passed']
    start=js(OUT/'training_started.json');assert start['planned_new_predictor_fits']==9 and start['new_GAN_fits']==0
    assert start['protocol_sha256']==sha(OUT/'protocol_before_training.json')
    assert record['time']<flight['time']<start['time']<ready['time']
    a,v,ref,tc,vc,mt,cached=precheck.verify_setup()
    guards=csv(OUT/'guard_reference_A.csv').set_index('seed');checks=[];memory_diagnostics=[]
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for arm in ARMS:
                fit,md=audit_fit(seed,arm,a,v,tc,vc,mt,guards.loc[seed]);checks.append(fit);memory_diagnostics.extend(md)
    for path,h in precheck.SOURCES.items():assert sha(track(path))==h,path
    inv=csv(OUT/'fit_inventory.csv');assert len(inv)==9 and inv.actual_new_fits.sum()==9
    assert set(zip(inv.seed,inv.arm))=={(s,arm) for s in SEEDS for arm in ARMS}
    t=csv(OUT/'validation_metrics.csv');events=csv(OUT/'event_metrics.csv')
    assert len(t)==sum(c['checkpoints'] for c in checks) and len(events)==12*len(t)
    assert not t.reused.any() and ready['evaluation_rows']==len(t)
    combined=pd.concat([cached,t],ignore_index=True);daily=[];merges=[];error=0.
    for row in combined.itertuples():
        f=csv(row.prediction_path);assert f.date.tolist()==v['dates'].tolist()
        close(f.observed_pm25,v['y_raw'],0,0);close(f.observed_lag1,v['observed_lag1'],0,0)
        p=f.predicted_pm25.to_numpy(float);metrics,rows=scores(v['dates'],v['y_raw'],v['observed_lag1'],p)
        for key,value in metrics.items():
            if hasattr(row,key):error=max(error,field_error(getattr(row,key),value))
        if not row.reused:
            actual=events[events.seed.eq(row.seed)&events.arm.eq(row.arm)&events.policy.eq(row.policy)].sort_values('event_id')
            assert len(actual)==12
            for (_,actualrow),expected in zip(actual.iterrows(),rows):
                for key,value in expected.items():error=max(error,field_error(actualrow[key],value))
        summary,merged=previous.prior.detection_diagnostics(v['dates'],v['y_raw'],p,rows,row.seed,row.arm,row.policy,bool(row.reused))
        daily.append(summary);merges.extend(merged)
    decision=js(OUT/'screening_decision.json')
    previous.decision_for(combined,'L_level','R_delta',decision)
    previous.decision_for(combined,'P_pool','R_delta',decision['practical_reference'])
    previous.decision_for(combined,'D_mse','R_delta',decision['previous_MSE_reference'])
    previous.decision_for(combined,'R_delta','J_joint',decision['joint_secondary'])
    assert decision['timing_improved_all_three']==ready['timing_improved_all_three']
    assert decision['lag_solved_all_three']==ready['lag_solved_all_three']
    assert decision['practical_reference']['lag_solved_all_three']==ready['practical_reference_solved']
    legacy=js(OUT/'legacy_protection_hashes.json')
    assert len(legacy)>=573
    for path,h in legacy.items():assert sha(track(path))==h,path
    for path,h in js(OUT/'source_hashes.json').items():assert sha(track(path))==h,path
    for path,h in SOURCES.items():assert sha(path)==h,path
    if REVIEW.exists():raise FileExistsError('No overwrite of completed independent audit')
    REVIEW.mkdir(parents=True)
    pd.DataFrame(daily).to_csv(REVIEW/'independent_daily_detection.csv',index=False)
    cols=['seed','arm','policy','reused','predicted_event_id','predicted_start','predicted_end','strict_true_event_ids','n_strict_true_events','ordinary_bridge_days']
    pd.DataFrame(merges,columns=cols).to_csv(REVIEW/'independent_merged_predicted_runs.csv',index=False)
    pd.DataFrame(memory_diagnostics).to_csv(REVIEW/'independent_memory_diagnostics.csv',index=False)
    result=dict(verified=True,new_predictor_fits=9,new_GAN_fits=0,audit_fits=0,audit_optimizer_steps=0,
        raw_source_rows_parsed=0,maximum_numeric_date='2022-02-28',no_outer_evaluation=True,
        original46_data_scalers_ordered_context_GAN_pools_orders_byte_identical=True,
        base_and_encoder_initial_parameters_exact_old=True,initial_function_matches_old_PM_masked_inputs_only=True,
        identical_full_initial_state_across_arms=True,trainable_parameters_per_model=8978,
        real_memory_rows=2178,synthetic_memory_rows=0,level_delta_targets_and_dates_independently_verified=True,
        first_two_complete_objectives_gradients_Adam_updates_moments_independently_verified=True,
        detach_and_joint_encoder_gradient_routes_independently_verified=True,
        direct_PM_policy_columns_zero_effect_zero_gradients_unchanged_weights_and_moments=True,
        all200_selection_metrics_independently_recomputed=True,
        cached_control_rows=len(cached),cached_control_fits_repeated=0,evaluation_rows=len(t),event_rows=len(events),
        combined_diagnostic_rows=len(daily),merged_run_rows=len(merges),memory_diagnostic_rows=len(memory_diagnostics),
        event_and_summary_error=error,inference_future_row_independence_checked=True,
        primary_solved=ready['lag_solved_all_three'],source_files_unchanged=True,checks=checks)
    result['legacy_previous_files_verified_unchanged']=len(legacy)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:value for k,value in result.items() if k!='checks'}
    receipt.update(sources_checked=len(SOURCES),auditor_sha256=sha(__file__),integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
