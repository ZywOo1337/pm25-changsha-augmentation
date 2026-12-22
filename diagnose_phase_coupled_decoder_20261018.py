"""Zero-fit, independent expert/phase diagnosis after decoder training.

True-phase expert errors are retrospective oracle diagnoses, never deployable
predictions. No future label, high-value stratum, or oracle selects an output.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
import torch
import phase_coupled_math_20261018 as independent

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'outputs/phase_coupled_decoder_20261018'
OUT=STUDY/'decoder_diagnostics'
PHASES=['rise','peak_turn','fall','trough_turn','other']
CAP='2022-02-28'
SOURCES={}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path=Path(path).resolve();value=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==value,path
    SOURCES[str(path)]=value
    return path


def read(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def bank(path):
    with np.load(track(path),allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def labels_from_scalar_loop(y,dates):
    dates=np.asarray(dates).astype('datetime64[D]')
    labels=np.full(len(y),-1,dtype=np.int64);valid=np.zeros(len(y),bool)
    for t in range(1,len(y)-1):
        if dates[t]-dates[t-1]!=np.timedelta64(1,'D') or dates[t+1]-dates[t]!=np.timedelta64(1,'D'):
            continue
        before,after=y[t]-y[t-1],y[t+1]-y[t]
        if before>5 and after>5:value=0
        elif before>5 and after < -5:value=1
        elif before < -5 and after < -5:value=2
        elif before < -5 and after>5:value=3
        else:value=4
        labels[t]=value;valid[t]=True
    return labels,valid


def rmse(pred,target):
    return float(np.sqrt(np.mean((pred-target)**2)))


def classification_metrics(labels,probability):
    pred=probability.argmax(axis=1);peak=labels==1;called=pred==1
    peak_count,ncalled=int(peak.sum()),int(called.sum());hits=int((peak&called).sum())
    both=0<peak_count<len(labels);prior=float(peak.mean())
    return dict(n=len(labels),macro_F1=float(f1_score(labels,pred,labels=np.arange(5),average='macro',zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(labels,pred)),
        peak_ROC_AUC=float(roc_auc_score(peak,probability[:,1])) if both else None,
        peak_AP=float(average_precision_score(peak,probability[:,1])) if peak_count else None,
        peak_class_prior=prior,constant_score_AP=prior,
        peak_recall=float(hits/peak_count) if peak_count else None,peak_precision=float(hits/ncalled) if ncalled else None,
        true_peak_count=peak_count,predicted_peak_count=ncalled,argmax_accuracy=float((pred==labels).mean()),
        unweighted_CE=float(-np.log(np.maximum(probability[np.arange(len(labels)),labels],1e-300)).mean()),
        mean_score_assigned_true_phase=float(probability[np.arange(len(labels)),labels].mean()))


def expert_metrics(y,mix,expert,probability,labels):
    selected=expert[np.arange(len(y)),labels]
    hard=expert[np.arange(len(y)),probability.argmax(axis=1)]
    sd=expert.std(axis=1,ddof=0);rg=np.ptp(expert,axis=1)
    correct=probability.argmax(axis=1)==labels
    return dict(n=len(y),mixture_RMSE=rmse(mix,y),mixture_MAE=float(abs(mix-y).mean()),
        mixture_bias=float((mix-y).mean()),
        oracle_true_phase_expert_RMSE_NOT_DEPLOYABLE=rmse(selected,y),
        oracle_true_phase_expert_MAE_NOT_DEPLOYABLE=float(abs(selected-y).mean()),
        oracle_true_phase_expert_bias_NOT_DEPLOYABLE=float((selected-y).mean()),
        predicted_argmax_expert_RMSE_DIAGNOSTIC_ONLY=rmse(hard,y),
        oracle_RMSE_improvement_over_mixture_NOT_DEPLOYABLE=rmse(mix,y)-rmse(selected,y),
        expert_std_mean=float(sd.mean()),expert_std_median=float(np.median(sd)),
        expert_range_mean=float(rg.mean()),expert_range_median=float(np.median(rg)),
        expert_range_q95=float(np.quantile(rg,.95)),numerically_identical_experts_fraction=float((rg<1e-10).mean()),
        truth_above_all_experts_fraction=float((y>expert.max(axis=1)).mean()),
        truth_below_all_experts_fraction=float((y<expert.min(axis=1)).mean()),
        truth_within_expert_envelope_fraction=float(((y>=expert.min(axis=1))&(y<=expert.max(axis=1))).mean()),
        true_phase_expert_above_mixture_fraction=float((selected>mix).mean()),
        true_phase_expert_closer_than_mixture_fraction=float((abs(selected-y)<abs(mix-y)).mean()),
        predicted_phase_correct_fraction=float(correct.mean()))


def main():
    assert (STUDY/'run_complete.json').exists(),'Wait for root run-complete signal before execution.'
    complete=read(STUDY/'run_complete.json')
    assert complete['completed'] and complete['actual_new_predictor_fits']==3
    assert complete['maximum_evaluation_date']==CAP
    if OUT.exists():raise FileExistsError('Existing diagnosis preserved; no silent rerun.')
    OUT.mkdir()
    for path in [Path(__file__),ROOT/'phase_coupled_math_20261018.py',ROOT/'turn_phase_math_20261018.py',ROOT/'sequence_context_math_20261018.py']:
        track(path)
    dump(OUT/'protocol_before_diagnosis.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
         new_fits=0,optimizer_steps=0,maximum_numeric_date=CAP,training_cap='2021-02-21',
         inference='frozen softmax mixture only; no labels or future input',
         labels='independent scalar incoming/outgoing strict +/-5 three-day phase, interior only',
         train_phase_rows=2176,validation_phase_rows=363,
         oracle='true-phase expert error uses retrospective ground-truth label; explicitly NOT DEPLOYABLE, never selected as a prediction',
         hard_expert='predicted-argmax expert is diagnostic comparison only; never replaces trained soft mixture',
         high_scope='true observed PM>75 is posthoc stratification only, not known inference gate',
         probability_scope='weighted CE softmax scores are not calibrated empirical probabilities',
         no_tuning=True,no_checkpoint_selection=True,all_existing_policies=True,all_three_seeds=True))
    a,v=bank(STUDY/'training_arrays.npz'),bank(STUDY/'validation_arrays.npz')
    tc,vc=bank(STUDY/'train_context.npz')['pooled'],bank(STUDY/'validation_context.npz')['pooled']
    assert str(a['dates'][-1])=='2021-02-21' and str(v['dates'][-1])==CAP
    assert len(a['dates'])==2178 and len(v['dates'])==365
    tx=a['X_normalized'];vx=(v['X_raw']-a['X_mean'])/a['X_scale']
    train_labels,train_valid=labels_from_scalar_loop(a['y_raw'],a['dates'])
    val_labels,val_valid=labels_from_scalar_loop(v['y_raw'],v['dates'])
    lab=bank(STUDY/'training_phase_labels.npz')
    np.testing.assert_array_equal(train_valid,lab['valid'])
    np.testing.assert_array_equal(train_labels[train_valid],lab['labels'][train_valid])
    assert int(train_valid.sum())==2176 and int(val_valid.sum())==363
    np.savez_compressed(OUT/'independent_phase_labels.npz',train_dates=a['dates'],train_labels=train_labels,train_valid=train_valid,
                        validation_dates=v['dates'],validation_labels=val_labels,validation_valid=val_valid)
    true_position=int(v['y_raw'].argmax());true_date=pd.Timestamp(str(v['dates'][true_position]))
    peak_window=np.abs((pd.to_datetime(v['dates'])-true_date).days)<=4
    all_classification=[];all_expert=[];all_confusion=[];all_phase_expert=[]
    windows=[];peak_summaries=[];available=[];max_pred_error=0.;max_probability_error=0.;max_mixture_identity_error=0.
    for seed in [42,2026,3407]:
        for policy in ['rmse_selected','timing_selected','fixed200']:
            folder=STUDY/f'predictor/seed_{seed}/arm_M_coupled'/policy
            cp_path=folder/'model.pt'
            if not cp_path.exists():
                missing=read(folder/'not_eligible.json')
                available.append(dict(seed=seed,arm='M_coupled',policy=policy,checkpoint_exists=False,reason=missing))
                continue
            cp=torch.load(track(cp_path),weights_only=False,map_location='cpu')
            state={k:value.detach().cpu().numpy() for k,value in cp['model_state'].items()}
            saved=pd.read_csv(track(folder/'predictions.csv'),float_precision='round_trip')
            np.testing.assert_array_equal(saved.date.to_numpy(str),v['dates'])
            np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),v['y_raw'])
            meta=dict(seed=seed,arm='M_coupled',policy=policy,epoch=int(cp['epoch']),phase_coefficient=float(cp['phase_coefficient']))
            available.append(dict(**meta,checkpoint_exists=True));outputs={}
            for split,x,context,y,dates,labels,valid in [
                    ('train',tx,tc,a['y_raw'],a['dates'],train_labels,train_valid),
                    ('validation',vx,vc,v['y_raw'],v['dates'],val_labels,val_valid)]:
                _,mix,logits,cache=independent._forward_cache(x,context,state)
                expert=cache['expert_raw'];probability=cache['phase_probability']
                _,public_mix,public_logits=independent.forward(x,context,state)
                np.testing.assert_array_equal(mix,public_mix);np.testing.assert_array_equal(logits,public_logits)
                assert np.isfinite(expert).all() and np.isfinite(mix).all() and (expert>=0).all()
                identity_error=float(abs((expert*probability).sum(axis=1)-mix).max())
                max_mixture_identity_error=max(max_mixture_identity_error,identity_error)
                np.testing.assert_allclose((expert*probability).sum(axis=1),mix,atol=2e-10,rtol=0)
                frame=pd.DataFrame(dict(date=dates,observed_pm25=y,mixture_predicted_pm25=mix,
                    phase_label_valid=valid,true_phase_id=labels,predicted_phase_id=probability.argmax(axis=1),
                    expert_std=expert.std(axis=1,ddof=0),expert_range=np.ptp(expert,axis=1),
                    maximum_expert_pm25=expert.max(axis=1),minimum_expert_pm25=expert.min(axis=1),
                    predicted_argmax_expert_pm25_DIAGNOSTIC_ONLY=expert[np.arange(len(y)),probability.argmax(axis=1)]))
                oracle=np.full(len(y),np.nan);oracle[valid]=expert[np.flatnonzero(valid),labels[valid]]
                frame['oracle_true_phase_expert_pm25_NOT_DEPLOYABLE']=oracle
                for k,name in enumerate(PHASES):
                    frame[f'phase_probability_{k}']=probability[:,k]
                    frame[f'expert_{k}_{name}_pm25']=expert[:,k]
                for key,value in meta.items():frame[key]=value
                frame.to_csv(OUT/f'{split}_seed{seed}_M_coupled_{policy}.csv',index=False)
                for subgroup,mask in [('all_days',valid),('true_high_days',valid&(y>75))]:
                    all_classification.append(dict(**meta,split=split,subgroup=subgroup,
                        **classification_metrics(labels[mask],probability[mask])))
                    all_expert.append(dict(**meta,split=split,subgroup=subgroup,
                        **expert_metrics(y[mask],mix[mask],expert[mask],probability[mask],labels[mask])))
                    cm=confusion_matrix(labels[mask],probability[mask].argmax(axis=1),labels=np.arange(5))
                    for actual in range(5):
                        for pred in range(5):
                            all_confusion.append(dict(**meta,split=split,subgroup=subgroup,
                                true_class=PHASES[actual],predicted_class=PHASES[pred],count=int(cm[actual,pred])))
                    for phase in range(5):
                        pmask=mask&(labels==phase)
                        if not pmask.any():continue
                        for decoder in range(5):
                            all_phase_expert.append(dict(**meta,split=split,subgroup=subgroup,
                                true_phase=PHASES[phase],expert=PHASES[decoder],n=int(pmask.sum()),
                                expert_RMSE_DIAGNOSTIC_ONLY=rmse(expert[pmask,decoder],y[pmask]),
                                expert_mean_DIAGNOSTIC_ONLY=float(expert[pmask,decoder].mean()),
                                observed_mean=float(y[pmask].mean()),mixture_RMSE=rmse(mix[pmask],y[pmask]),
                                same_phase_expert=phase==decoder))
                outputs[split]=(frame,mix,expert,probability)
            val_frame,mix,expert,probability=outputs['validation']
            pred_error=float(abs(mix-saved.predicted_pm25.to_numpy()).max())
            probability_error=float(abs(probability-saved[[f'phase_probability_{k}' for k in range(5)]].to_numpy()).max())
            max_pred_error=max(max_pred_error,pred_error);max_probability_error=max(max_probability_error,probability_error)
            np.testing.assert_allclose(mix,saved.predicted_pm25.to_numpy(),atol=2e-10,rtol=0)
            np.testing.assert_allclose(probability,saved[[f'phase_probability_{k}' for k in range(5)]].to_numpy(),atol=2e-12,rtol=0)
            window=val_frame[peak_window].copy();window['relative_day']=(pd.to_datetime(window.date)-true_date).dt.days
            window['true_phase_name']=[PHASES[k] if k>=0 else 'invalid_boundary' for k in window.true_phase_id]
            window['predicted_phase_name']=[PHASES[k] for k in window.predicted_phase_id]
            windows.append(window)
            before,current,after=true_position-1,true_position,true_position+1
            win_ids=np.flatnonzero(peak_window);win_max=int(win_ids[mix[win_ids].argmax()])
            peak_summaries.append(dict(**meta,true_peak_date=str(v['dates'][current]),true_peak_value=float(v['y_raw'][current]),
                true_peak_class=PHASES[int(val_labels[current])],predicted_true_peak_class=PHASES[int(probability[current].argmax())],
                true_peak_phase_correct=bool(probability[current].argmax()==val_labels[current]),
                true_peak_class_score=float(probability[current,int(val_labels[current])]),
                previous_peak_score=float(probability[before,1]),nextday_peak_score=float(probability[after,1]),
                mixture_on_true_peak=float(mix[current]),mixture_previous=float(mix[before]),mixture_nextday=float(mix[after]),
                oracle_true_phase_expert_on_true_peak_NOT_DEPLOYABLE=float(expert[current,int(val_labels[current])]),
                peak_expert_on_true_peak=float(expert[current,1]),peak_expert_nextday=float(expert[after,1]),
                maximum_expert_on_true_peak=float(expert[current].max()),minimum_expert_on_true_peak=float(expert[current].min()),
                truth_above_all_experts_at_true_peak=bool(v['y_raw'][current]>expert[current].max()),
                peak_expert_minus_mixture_on_true_peak=float(expert[current,1]-mix[current]),
                expert_std_on_true_peak=float(expert[current].std(ddof=0)),expert_range_on_true_peak=float(np.ptp(expert[current])),
                actual_incoming_change=float(v['y_raw'][current]-v['y_raw'][before]),predicted_incoming_change=float(mix[current]-mix[before]),
                actual_outgoing_change=float(v['y_raw'][after]-v['y_raw'][current]),predicted_outgoing_change=float(mix[after]-mix[current]),
                peak_expert_outgoing_change=float(expert[after,1]-expert[current,1]),
                window_prediction_max_date=str(v['dates'][win_max]),
                window_prediction_max_offset_days=int((np.datetime64(str(v['dates'][win_max]))-np.datetime64(str(v['dates'][current]))).astype(int)),
                annual_prediction_max_date=str(v['dates'][mix.argmax()]),
                note='local window argmax does not replace existing event matching; true-phase expert is not a deployable forecast'))
    pd.DataFrame(all_classification).to_csv(OUT/'phase_classification_metrics.csv',index=False)
    expert_frame=pd.DataFrame(all_expert);expert_frame.to_csv(OUT/'expert_and_oracle_metrics.csv',index=False)
    pd.DataFrame(all_confusion).to_csv(OUT/'phase_confusion_long.csv',index=False)
    pd.DataFrame(all_phase_expert).to_csv(OUT/'expert_performance_by_true_phase_DIAGNOSTIC_ONLY.csv',index=False)
    pd.concat(windows,ignore_index=True).to_csv(OUT/'highest_true_peak_plusminus4_all_seeds_policies.csv',index=False)
    pd.DataFrame(peak_summaries).to_csv(OUT/'highest_peak_expert_phase_summary.csv',index=False)
    dump(OUT/'checkpoint_availability.json',available)
    for path,expected in SOURCES.items():assert sha(path)==expected,path
    dump(OUT/'source_hashes.json',SOURCES)
    products={str(path.resolve()):sha(path) for path in OUT.rglob('*') if path.is_file()}
    dump(OUT/'completion_receipt.json',dict(completed=True,passed=True,completed_utc=datetime.now(timezone.utc).isoformat(),
        new_fits=0,optimizer_steps=0,models_replayed=sum(row['checkpoint_exists'] for row in available),
        missing_checkpoints=sum(not row['checkpoint_exists'] for row in available),
        train_labeled_rows=2176,validation_labeled_rows=363,maximum_numeric_date=CAP,
        oracle_is_not_deployable=True,no_true_phase_routing_at_inference=True,no_parameter_or_checkpoint_selection=True,
        maximum_concentration_replay_absolute_error=max_pred_error,
        maximum_phase_probability_replay_absolute_error=max_probability_error,
        maximum_mixture_weighted_expert_identity_absolute_error=max_mixture_identity_error,
        no_outer_evaluation=True,original_sources_unchanged=True,products=products))
    print(pd.DataFrame(peak_summaries).to_string(index=False))
    print(json.dumps(dict(passed=True,models_replayed=sum(row['checkpoint_exists'] for row in available),
        concentration_replay_max=max_pred_error,probability_replay_max=max_probability_error,mixture_identity_max=max_mixture_identity_error)))


if __name__=='__main__':
    main()
