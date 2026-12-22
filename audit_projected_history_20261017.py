"""Separate NumPy recomputation; no optimizer updates or new model fits."""
from pathlib import Path
import argparse
import json
import hashlib
import audit_seasonal_pilot_20261017 as mathbase
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/projected_history_hybrid_20261017'
PREVIOUS=ROOT/'outputs/history_compatible_hybrid_20261017'
REVIEW=ROOT/'diagnostics/projected_history_review_20261017'
SOURCES={}
SEEDS=[42,2026,3407]
ARMS=[f'{p}_w{w}' for p in ['R0','R1'] for w in ['005','010','025']]
sha=mathbase.sha;close=mathbase.close


def track(p):
    p=Path(p).resolve();d=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==d,p
    SOURCES[str(p)]=d;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8'))
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def prepared():
    metadata=js(OUT/'gan_metadata.json');b=bank(OUT/'gan_training_bundle.npz');a=bank(OUT/'training_arrays.npz')
    info=js(OUT/'AP_bridge.json');centers=csv(OUT/'cluster_centers.csv')
    assert metadata['train_end']=='2021-02-21' and max(a['dates'].tolist())=='2021-02-21'
    protocol=js(OUT/'protocol_before_processing.json')['protocol']
    assert protocol['primary']=='R1_w010' and protocol['planned_new_GAN_fits']==0 and protocol['planned_new_MLP_fits']==18
    for name in ['training_arrays.npz','training_reference.json','split.json','validation_arrays.npz',
                 'gan_training_bundle.npz','gan_metadata.json','AP_bridge.json','cluster_centers.csv']:
        assert sha(track(OUT/name))==sha(track(PREVIOUS/name))
    result=[]
    for r in csv(OUT/'generation_summary.csv').itertuples():
        p=bank(OUT/f'shared/seed_{r.seed}/candidate_plan.npz')
        for name in ['candidate_plan.npz','predictor_initial.pt','training_plan.npz']:
            assert sha(track(OUT/f'shared/seed_{r.seed}'/name))==sha(track(PREVIOUS/f'shared/seed_{r.seed}'/name))
        old=bank(r.origin);saved=bank(OUT/f'generation/seed_{r.seed}/arm_{r.arm}/candidate_audit.npz')
        requested=np.repeat(p['requested_AP'],64);positions=np.repeat(p['source_positions'],64)
        expected=old['raw'].copy();failed=old['chosen_trial']<0;projected=np.repeat(failed,64)
        for slot in np.flatnonzero(failed):
            ids=slice(slot*64,(slot+1)*64);prev=b['previous_full'][p['source_positions'][slot]]
            lower=prev[:18]+b['bounds_lo'][:18]-b['tolerance'][:18]
            upper=prev[:18]+b['bounds_hi'][:18]+b['tolerance'][:18]
            lower[0]=np.expm1(np.log1p(prev[0])+b['bounds_lo'][0]-b['tolerance'][0])
            upper[0]=min(np.expm1(np.log1p(prev[0])+b['bounds_hi'][0]+b['tolerance'][0]),metadata['maximum'])
            for j,name in enumerate(metadata['primitive_names']):
                if name in ['PM25','MDA8','NO2','BLH','SLP','SSR','T2m','TP']:lower[j]=max(lower[j],0.)
            lower[4]=max(lower[4],0.);upper[4]=min(upper[4],100.)
            lower[8]=max(lower[8],0.);upper[8]=min(upper[8],1.)
            equal=lower==upper;ll=np.nextafter(lower,upper);hh=np.nextafter(upper,lower)
            ll[equal]=lower[equal];hh[equal]=upper[equal]
            # Independent min/max formulation of coordinate projection.
            values=np.maximum(np.minimum(old['raw'][ids,:18],hh),ll)
            wind=np.sqrt(values[:,9]**2+values[:,10]**2)
            expected[ids]=np.column_stack([values,wind,values[:,3]*wind,values[:,1]+values[:,2]])
        # hypot and sqrt differ by at most floating-point rounding.
        close(saved['raw'],expected,atol=2e-10,rtol=2e-15)
        close(saved['raw'][~projected],old['raw'][~projected],0,0)
        close(saved['projected_rows'],projected,0,0)
        assert np.array_equal(saved['raw'][:,0],old['raw'][:,0]),'No PM labels changed in actual experiment'
        masks=mathbase.domain_and_acceptance(saved['raw'],positions,requested,b,metadata,info,centers)
        for name,mask in masks.items():np.testing.assert_array_equal(saved[name],mask)
        m=masks['accepted'].reshape(109,64);chosen=np.where(m.any(1),m.argmax(1),-1)
        close(saved['chosen_trial'],chosen,0,0);assert (chosen>=0).all()
        close(chosen[~failed],old['chosen_trial'][~failed],0,0)
        ix=np.arange(109)*64+chosen;accepted=bank(OUT/f'generation/seed_{r.seed}/arm_{r.arm}/accepted.npz')
        close(accepted['full_raw'],saved['raw'][ix],0,0)
        close(accepted['X_raw'],np.column_stack([saved['raw'][ix,1:],a['X_raw'][p['source_positions'],-6:]]),0,0)
        close(accepted['y_raw'],saved['raw'][ix,0],0,0)
        for name in ['source_positions','context_ids','requested_AP','source_high_run']:close(accepted[name],p[name],0,0)
        close(np.bincount(accepted['requested_AP'],minlength=len(b['quotas'])),b['quotas'],0,0)
        result.append(dict(seed=r.seed,arm=r.arm,qualified=True,repaired_slots=int(failed.sum()),
            projected_candidate_rows=int(projected.sum()),PM_unchanged=True))
    assert len(result)==6 and sum(x['projected_candidate_rows'] for x in result)==1280
    full=bank(OUT/'generation/seed_3407/arm_R1/accepted.npz')
    oldfull=bank(PREVIOUS/'generation/seed_3407/arm_P1/accepted.npz')
    for name in full:close(full[name],oldfull[name],0,0)
    for p,d in js(OUT/'prepared_source_hashes.json').items():assert sha(track(p))==d,p
    return dict(passed=True,pools=result,reused_raw_candidate_rows=41856,
                arithmetic_projection_rows=1280,new_GAN_fits=0,new_GAN_forward_calls=0,
                source_table_reads=0,validation_numeric_reads=0,new_AP_fits=0,
                prior_accepted_slots_exact=True,all_six_pools_109=True,
                unchanged_R1_seed3407_pool_exact=True),a


def complete():
    ready=js(OUT/'run_complete.json');assert ready['completed'] and ready['actual_new_MLP_fits']==18
    pre,a=prepared();validation=bank(OUT/'validation_arrays.npz')
    assert len(validation['dates'])==365 and max(validation['dates'].tolist())=='2022-02-28'
    mathbase.OUT=OUT;mathbase.track=track
    checks=[audit_predictor(OUT/f'predictor/seed_{s}/arm_{arm}',arm,s,a,validation) for s in SEEDS for arm in ARMS]
    table=csv(OUT/'validation_metrics.csv');events=csv(OUT/'event_metrics.csv')
    assert len(table)==48 and len(events)==576
    error=eventerror=0.
    for r in table.itertuples():
        pred=csv(r.prediction_path);y=validation['y_raw'];lag=validation['observed_lag1'];p=pred.predicted_pm25.to_numpy()
        np.testing.assert_array_equal(pred.date.to_numpy(str),validation['dates'])
        close(pred.observed_pm25,y,0,0);close(pred.observed_lag1,lag,0,0)
        for k,v in mathbase.independent_metrics(y,lag,p).items():
            if hasattr(r,k):error=max(error,close(getattr(r,k),v,1e-10,1e-12))
        er,em=mathbase.independent_event_metrics(validation['dates'],y,p)
        for k,v in em.items():error=max(error,close(getattr(r,k),np.nan if v is None else v,1e-10,1e-12))
        actual=events[(events.seed==r.seed)&events.arm.eq(r.arm)&events.policy.eq(r.policy)].sort_values('event_id')
        assert len(actual)==len(er)
        for (_,row),expected in zip(actual.iterrows(),er):
            for k,v in expected.items():
                if v is None:assert pd.isna(row[k])
                elif isinstance(v,str):assert row[k]==v
                else:eventerror=max(eventerror,close(row[k],v,1e-10,1e-12))
    decision=js(OUT/'screening_decision.json');selected=table[table.policy.eq('selected')]
    for r in decision['results']:
        arow=selected[(selected.seed==r['seed'])&selected.arm.eq('A')].iloc[0]
        q=selected[(selected.seed==r['seed'])&selected.arm.eq('R1_w010')].iloc[0]
        expected=dict(high_lower=q.rmse_high<arow.rmse_high,all_not_worse=q.rmse_all<=arow.rmse_all,
            clean_not_worse=q.rmse_clean<=arow.rmse_clean,transition_not_worse=q.rmse_transition_down<=arow.rmse_transition_down,
            extreme_not_worse=q.rmse_gt150<=arow.rmse_gt150,
            highest_day_absolute_error_not_worse=abs(q.peak_prediction-q.peak_observed)<=abs(arow.peak_prediction-arow.peak_observed),
            event_amplitude_lower=q.event_peak_amplitude_rmse<arow.event_peak_amplitude_rmse,
            misses_not_more=q.n_missed_events<=arow.n_missed_events,
            timing_sum_not_more=q.matched_peak_time_absolute_error_sum<=arow.matched_peak_time_absolute_error_sum)
        assert r['criteria']==expected and r['passed']==all(expected.values())
    assert decision['all_three_passed']==all(r['passed'] for r in decision['results'])==ready['primary_gate_passed']
    for p,d in js(OUT/'source_hashes.json').items():assert sha(track(p))==d,p
    for p,d in SOURCES.items():assert sha(p)==d,p
    result=dict(verified=True,new_MLP_fits=18,new_GAN_fits=0,reused_GANs=6,audit_fits=0,audit_optimizer_updates=0,
        generation=pre,predictor_checks=checks,evaluation_rows=48,event_rows=576,
        metric_max_abs_error=error,event_max_abs_error=eventerror,
        primary_gate_passed=decision['all_three_passed'],no_outer_evaluation=True,all_frozen_sources_unchanged=True)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:v for k,v in result.items() if k not in ['generation','predictor_checks']}
    receipt.update(sources_checked=len(SOURCES),auditor_sha256=sha(__file__),audit_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json',receipt);return receipt


def forbidden(*args,**kw):raise AssertionError('Audit never takes optimizer steps')


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',action='store_true');p.add_argument('--complete',action='store_true');args=p.parse_args()
    torch.set_num_threads(1);torch.optim.Adam.step=forbidden;mathbase.track=track;track(__file__)
    track(ROOT/'audit_seasonal_pilot_20261017.py')
    with threadpool_limits(limits=1):
        if args.prepared:
            result,_=prepared();write(REVIEW/'prepared_audit.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
        elif args.complete:print(json.dumps(complete(),ensure_ascii=False,indent=2))
        else:p.error('choose --prepared or --complete')


# Explicit NumPy MLP audit inserted below, with only auxiliary pool path/weight adapter.

checkpoint=mathbase.checkpoint
npz=bank
states_equal=mathbase.states_equal
tensor_numpy=mathbase.tensor_numpy
positive_forward_gradient=mathbase.positive_forward_gradient
first_adam=mathbase.first_adam
independent_metrics=mathbase.independent_metrics
def audit_predictor(folder, arm, seed, a, validation):
    fit = js(folder/"fit_audit.json")
    assert fit["synthetic_weight"]==int(arm.split("_w")[1])/100
    assert fit["status"] == "completed" and fit["actual_new_fits"] == 1
    assert fit["epochs"] == 200 and fit["optimizer_steps"] == 1800
    initial = checkpoint(OUT/f"shared/seed_{seed}/predictor_initial.pt")
    orders = npz(OUT/f"shared/seed_{seed}/training_plan.npz")
    witness = checkpoint(folder/"first_update_witness.pt")
    states_equal(witness["before"], initial)
    ids = orders["real_orders"][0, :256]
    auxids = np.array_split(orders["aux_orders"][0], 9)[0] if arm != "A" else np.array([], int)
    close(tensor_numpy(witness["real_ids"]), ids, 0, 0)
    close(tensor_numpy(witness["aux_ids"]), auxids, 0, 0)
    close(tensor_numpy(witness["real_X"]), a["X_normalized"][ids], 0, 0)
    close(tensor_numpy(witness["real_y"]), a["y_normalized"][ids], 0, 0)
    r = js(OUT/"training_reference.json")["reference"]
    if arm != "A":
        bank = npz(OUT/f"generation/seed_{seed}/arm_{arm.split('_')[0]}/accepted.npz")
        ax, ay = (bank["X_raw"]-a["X_mean"])/a["X_scale"], (bank["y_raw"]-r["y_min"])/r["y_span"]
        close(tensor_numpy(witness["aux_X"]), ax[auxids], 0, 0)
        close(tensor_numpy(witness["aux_y"]), ay[auxids], 0, 0)
    else:
        ax, ay = np.empty((0, 26)), np.empty(0)
    xx = np.concatenate([a["X_normalized"][ids], ax[auxids]])
    yy = np.r_[a["y_normalized"][ids], ay[auxids]]
    weights = np.r_[np.ones(len(ids)), np.full(len(auxids), float(fit["synthetic_weight"]))]
    objective, _, _, gradients = positive_forward_gradient(xx, yy, weights, initial)
    objective_error = close(tensor_numpy(witness["objective"]), objective, 1e-12, 1e-12)
    parameters = {name: value for name, value in initial.items() if name in gradients}
    after, moments = first_adam(parameters, gradients)
    gradient_error = update_error = moment_error = 0.
    for name in gradients:
        gradient_error = max(gradient_error, close(tensor_numpy(witness["gradients"][name]), gradients[name], 1e-12, 1e-10))
        update_error = max(update_error, close(tensor_numpy(witness["after"][name]), after[name], 1e-12, 1e-10))
        saved = witness["adam_state"][name]
        assert int(float(saved["step"])) == 1
        for key in ("exp_avg", "exp_avg_sq"):
            moment_error = max(moment_error, close(tensor_numpy(saved[key]), moments[name][key], 1e-12, 1e-10))
    history = csv(folder/"training_history.csv")
    predictions = npz(folder/"validation_trajectory.npz")["raw_predictions"]
    assert len(history) == 200 and predictions.shape == (200, 365)
    assert np.isfinite(predictions).all() and (predictions >= 0).all()
    close(history.epoch, np.arange(1, 201), 0, 0)
    close(history.optimizer_steps, 9*np.arange(1, 201), 0, 0)
    metric_error = 0.
    for i, prediction in enumerate(predictions):
        recalculated = independent_metrics(validation["y_raw"], validation["observed_lag1"], prediction)
        for name, value in recalculated.items():
            if name in history:
                metric_error = max(metric_error, close(history[name].iloc[i], value, 1e-11, 1e-12))
    chosen = int(np.argmin(history.rmse_all.to_numpy(float)))+1
    assert chosen == fit["selected_epoch"]
    old_error = None
    if arm == "A":
        old_predictions = npz(OLD/f"seed_{seed}/MSE/validation_trajectory.npz")["raw_predictions"]
        old_error = close(predictions, old_predictions, 1e-10, 1e-12)
        close(fit["old_A_trajectory_max_abs_error"], old_error, 0, 0)
    vx = (validation["X_raw"]-a["X_mean"])/a["X_scale"]
    checkpoint_error = 0.
    for policy, epoch in (("selected", chosen), ("fixed200", 200)):
        model = checkpoint(folder/policy/"model.pt")
        assert model["epoch"] == epoch and model["arm"] == arm and model["seed"] == seed
        assert model["training_end"] == "2021-02-21" and model["validation_end"] == "2022-02-28"
        states = model["model_state"]
        for name, expected in (("y_min", r["y_min"]), ("y_span", r["y_span"]), ("y_mean", r["y_mean"])):
            close(float(states[name]), expected, 0, 0)
        _, _, forward, _ = positive_forward_gradient(vx, np.zeros(365), np.ones(365), states)
        checkpoint_error = max(checkpoint_error, close(predictions[epoch-1], forward, 1e-10, 1e-12))
        for state in model["optimizer_state"]["state"].values():
            assert int(float(state["step"])) == epoch*9
        table = csv(folder/policy/"predictions.csv")
        np.testing.assert_array_equal(table.date.to_numpy(str), validation["dates"])
        close(table.observed_pm25, validation["y_raw"], 0, 0)
        close(table.observed_lag1, validation["observed_lag1"], 0, 0)
        close(table.predicted_pm25, predictions[epoch-1], 0, 0)
    return dict(seed=seed, arm=arm, selected_epoch=chosen, passed=True,
                objective_max_abs_error=objective_error, independent_positive_MLP_gradient_max_abs_error=gradient_error,
                independent_first_Adam_update_max_abs_error=update_error,
                independent_Adam_moment_max_abs_error=moment_error, trajectory_metrics_max_abs_error=metric_error,
                NumPy_checkpoint_forward_max_abs_error=checkpoint_error, A_old_trajectory_max_abs_error=old_error)


if __name__=='__main__':main()
