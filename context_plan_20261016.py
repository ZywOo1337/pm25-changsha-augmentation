"""Training-only v1 cross-AP historical context plans, without model fitting.

Only the primary slot is used for generation. Candidate queues are diagnostic;
neither a failed noise attempt nor a failed seed may change its frozen history.
Passing this statistical history rule does not establish chemical causality.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parent
DEFAULT_OUT=ROOT/'diagnostics/context_expansion_design_20261016/v1_corrected_RH'
SOURCE=ROOT/'data/supplied_data.csv'
OLD=ROOT/'outputs/class_consistency_20261013'
FOLDS={'main':'2022-02-28','historical_2020':'2020-02-29','historical_2021':'2021-02-28'}
SEEDS=(42,2026,3407)
PRIMITIVES=['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10',
    'U100','V100','U500','V500','U850','V850','TP']
FULL_NAMES=PRIMITIVES+['WS','DI','RI_proxy']
CHEMICAL=['MDA8','NO2']
METEOROLOGY=[name for name in PRIMITIVES if name not in ['PM25',*CHEMICAL]]
WINDOW=7
SEASON_DAYS=60.
RADIUS_QUANTILE=.90
MAX_NOISE_ATTEMPTS=64


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    a=np.ascontiguousarray(value)
    h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def protocol():
    return dict(version='v1_frozen_20261016_RH_replication_corrected',new_fits=0,new_generated_rows=0,
        folds=FOLDS,seeds=SEEDS,history_ids='context_id-7 .. context_id-1',
        endpoint_labels='only training native AP and source-event metadata, never inference predictors',
        history_numeric_screen_uses_current_endpoint_values=False,
        scaler_domain='all unique days of each original real training prefix',
        original_preprocessing_replication='RH.clip(0,100) before normalization; exact saved21-dimensional minimum/span',
        scaler_mean='population arithmetic mean',scaler_std='population std ddof=0; values<1e-8 replaced by1',
        block_names=['PM_relative_log_shape','chemical','meteorology'],
        PM_shape='[log1p(PM_t-7)-log1p(PM_t-1),...,0] / std_train(log1p(PM))',
        chemical=CHEMICAL,meteorology=METEOROLOGY,
        block_dimensions=[7,14,105],distance='sqrt((RMS_PM^2+RMS_chemical^2+RMS_met^2)/3)',
        candidate_gate=dict(circular_season_period_days=365.25,maximum_season_difference_days=SEASON_DAYS,
            past_phase='same boolean PM_t-1-PM_t-2>0; zero joins nonrise',
            distinct_source_units=True,minimum_endpoint_id_separation=8),
        source_unit='latest real PM>75 event in context_id-7..context_id (training endpoint allowed for source metadata only); otherwise fixed 28-day block',
        real_high_event='adjacent real training PM>75 days with separation<=7 belong to same event',
        radius='pooled q90(linear) of same-AP nearest eligible history after leaving same source/window; only finite NN rows',
        AP_without_any_finite_native_calibration_neighbor='no cross-AP extension; preplanned native fallback',
        pair_anchor='nearest eligible target-AP real context; distance ties by endpoint_id',
        allocation='cycle past PM<=35, (35,75], >75 then source events; unique cross-context rows before native fallback',
        slot='fixed target AP, donor endpoint_id, actual history context_id, both native AP/source events',
        candidate_queue='diagnostic only; not a retry/fallback chain',
        fallback='fixed before generation; donor=context within target AP, explicitly marked native fallback',
        generation='only frozen primary history; at most64 noise draws; no context change after rejection',
        paired_control='GAN and donor endpoint-history recombination share same slot; joint acceptance contract handled by runner',
        fixed_AP_quotas_total_N_generated_weight_point25_and_physics_thresholds=True,
        cross_AP_is_out_of_training_condition_combination=True,
        PM_level_removed_is_additional_scale_transfer_hypothesis=True,
        history_acceptance_does_not_establish_endpoint_transition_validity=True,
        no_forced_delta_or_peak_target=True,no_validation_or_test_target_read=True,
        zero_cross_AP_acceptance_and_failed_quota_are_reportable=True,
        no_new_independent_real_events=True)


def _event_metadata(data,ids):
    y=data.PM25.to_numpy(float);dates=pd.to_datetime(data.date)
    event_at=np.full(len(data),-1,dtype=int);event=-1;last=None
    for i in np.flatnonzero(y>75):
        if last is None or i-last>7:event+=1
        event_at[i]=event;last=i
    records=[]
    for i in ids:
        history=event_at[i-WINDOW:i];past=history[history>=0]
        hist_key=f'event_{int(past[-1]):04d}' if len(past) else f'background_{(i-1)//28:04d}'
        whole=event_at[i-WINDOW:i+1];sources=whole[whole>=0]
        source_key=f'event_{int(sources[-1]):04d}' if len(sources) else f'background_{i//28:04d}'
        endpoint_key=f'event_{int(event_at[i]):04d}' if event_at[i]>=0 else f'background_{i//28:04d}'
        records.append(dict(context_id=int(i),context_date=str(dates.iloc[i].date()),
            source_unit=source_key,history_source_event=hist_key,endpoint_source_event=endpoint_key,
            lag1=float(y[i-1]),past_delta=float(y[i-1]-y[i-2]),past_rise=bool(y[i-1]-y[i-2]>0)))
    return pd.DataFrame(records)


def load_training_contexts(fold):
    """Read nrows of a real training prefix only; return exact primitive histories."""
    folder=OLD/f'fold_{fold}'
    prep_path=folder/'fold_preprocessing.json';labels_path=folder/'eligible_training_clusters.csv'
    quota_path=folder/'quota_capped_inverse.json'
    prep=json.loads(prep_path.read_text(encoding='utf-8'))
    quotas=np.asarray(json.loads(quota_path.read_text(encoding='utf-8'))['quotas'],dtype=int)
    labels_frame=pd.read_csv(labels_path)
    n=int(prep['n_train'])
    data=pd.read_csv(SOURCE,nrows=n,float_precision='round_trip')
    data['date']=pd.to_datetime(data.Date.astype(str),format='%Y%m%d')
    rh_outside=data.loc[~data.RH.between(0,100),['Date','RH']].to_dict('records')
    data['RH']=data.RH.clip(0,100)
    data['WS']=np.hypot(data.U10.to_numpy(float),data.V10.to_numpy(float))
    data['DI']=data.BLH.to_numpy(float)*data.WS.to_numpy(float)
    data['RI_proxy']=data.NO2.to_numpy(float)+data.MDA8.to_numpy(float)
    assert len(data)==n and str(data.date.iloc[-1].date())==FOLDS[fold]
    assert data.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    assert np.isfinite(data[PRIMITIVES].to_numpy(float)).all() and data.PM25.ge(0).all()
    ids=labels_frame.endpoint_id.to_numpy(int);labels=labels_frame.cluster.to_numpy(int)
    np.testing.assert_array_equal(ids,np.arange(WINDOW,n))
    assert len(quotas)>labels.max() and quotas.min()>=0
    assert labels_frame.date.tolist()==data.date.iloc[ids].dt.strftime('%Y-%m-%d').tolist()
    raw=data[PRIMITIVES].to_numpy(float)
    history=np.stack([raw[i-WINDOW:i] for i in ids])
    metadata=_event_metadata(data,ids)
    metadata['context_position']=np.arange(len(ids));metadata['native_AP']=labels
    day=data.date.iloc[ids].dt.dayofyear.to_numpy(float)
    metadata['season_phase']=(day/365.25)%1.
    mean=raw.mean(axis=0);sd=raw.std(axis=0,ddof=0);sd=np.where(sd<1e-8,1.,sd)
    pm_std=float(np.log1p(raw[:,0]).std(ddof=0));pm_std=pm_std if pm_std>=1e-8 else 1.
    pm=(np.log1p(history[:,:,0])-np.log1p(history[:,-1,0])[:,None])/pm_std
    chem_indices=[PRIMITIVES.index(name) for name in CHEMICAL]
    met_indices=[PRIMITIVES.index(name) for name in METEOROLOGY]
    chemical=((history[:,:,chem_indices]-mean[chem_indices])/sd[chem_indices]).reshape(len(ids),-1)
    met=((history[:,:,met_indices]-mean[met_indices])/sd[met_indices]).reshape(len(ids),-1)
    blocks=[pm,chemical,met]
    descriptor=np.concatenate([block/np.sqrt(3*block.shape[1]) for block in blocks],axis=1)
    assert descriptor.shape==(len(ids),126) and np.isfinite(descriptor).all()
    scaler=dict(primitives=PRIMITIVES,mean=mean.tolist(),std=sd.tolist(),log_PM_std=pm_std,
        n_unique_train_days=n,ddof=0,std_floor=1e-8,replacement_for_constant_std=1.,
        feature_descriptor_sha256=array_sha(descriptor),raw_history_sha256=array_sha(history))
    sources={str(p.resolve()):sha(p) for p in (SOURCE,prep_path,labels_path,quota_path,Path(__file__))}
    minimum=np.asarray(prep['full_minimum'],dtype=float);span=np.asarray(prep['full_span'],dtype=float)
    expected_minimum=data[FULL_NAMES].min().to_numpy(float)
    expected_span=np.maximum(data[FULL_NAMES].max().to_numpy(float)-expected_minimum,1e-8)
    np.testing.assert_array_equal(minimum,expected_minimum)
    np.testing.assert_array_equal(span,expected_span)
    normalized_history=((history-minimum[:18])/span[:18]).astype(np.float32)
    old_daily_normalized=((data[FULL_NAMES].to_numpy(float)-minimum)/span).astype(np.float32)
    old_window_context=np.stack([old_daily_normalized[i-WINDOW:i,:18] for i in ids])
    np.testing.assert_array_equal(normalized_history,old_window_context)
    replication=dict(RH_clipped_original_rows=rh_outside,original_RH_clip_replicated=True,
        full21_minimum_exact=True,full21_span_exact=True,old_float32_window_context_exact=True,
        normalized_history_sha256=array_sha(normalized_history))
    return dict(fold=fold,data=data,ids=ids,labels=labels,quotas=quotas,history=history,
        normalized_history=normalized_history,full_daily=data[FULL_NAMES].to_numpy(float),
        full_names=FULL_NAMES,minimum=minimum,span=span,
        metadata=metadata,descriptor=descriptor,scaler=scaler,preprocessing=prep,
        preprocessing_replication_audit=replication,source_sha256=sources)


def calibrate_and_candidates(bundle):
    """No training fits: same-AP leave-source NN radius plus cross-AP eligibility."""
    meta=bundle['metadata'];ids=bundle['ids'];labels=bundle['labels'];z=bundle['descriptor']
    distances=cdist(z,z,metric='euclidean')
    season=np.abs(meta.season_phase.to_numpy()[:,None]-meta.season_phase.to_numpy()[None,:])
    season=np.minimum(season,1-season)*365.25
    source=meta.source_unit.to_numpy();phase=meta.past_rise.to_numpy(bool)
    gate=(season<=SEASON_DAYS)&(np.abs(ids[:,None]-ids[None,:])>=8)
    gate&=source[:,None]!=source[None,:]
    gate&=phase[:,None]==phase[None,:]
    native=np.where(gate&(labels[:,None]==labels[None,:]),distances,np.inf)
    nn_position=native.argmin(axis=1);nn_distance=native[np.arange(len(ids)),nn_position]
    finite=np.isfinite(nn_distance)
    radius=float(np.quantile(nn_distance[finite],RADIUS_QUANTILE,method='linear')) if finite.any() else None
    calibration=meta.copy();calibration['native_neighbor_exists']=finite
    calibration['native_neighbor_context_id']=np.where(finite,ids[nn_position],-1)
    calibration['native_neighbor_distance']=np.where(finite,nn_distance,np.nan)
    nclass=len(bundle['quotas']);n=len(ids)
    eligible=np.zeros((nclass,n),dtype=bool)
    anchor=np.full((nclass,n),-1,dtype=int);best=np.full((nclass,n),np.inf)
    candidates=[];reachability=[]
    for target_AP,quota in enumerate(bundle['quotas']):
        positions=np.flatnonzero(labels==target_AP)
        ncal=int(finite[positions].sum())
        if len(positions):
            scores=np.where(gate[positions],distances[positions],np.inf)
            chosen=scores.argmin(axis=0);closest=positions[chosen]
            values=scores[chosen,np.arange(n)]
            allowed=(labels!=target_AP)&np.isfinite(values)&(values<=radius) if radius is not None else np.zeros(n,bool)
            if ncal==0:allowed[:]=False
            anchor[target_AP]=closest;best[target_AP]=values;eligible[target_AP]=allowed
            for position in np.flatnonzero(allowed):
                donor=int(closest[position]);context=int(position)
                lo,hi=(0,7),(7,21)
                pm=float(np.sqrt(3)*np.linalg.norm(z[donor,0:7]-z[context,0:7]))
                chemical=float(np.sqrt(3)*np.linalg.norm(z[donor,7:21]-z[context,7:21]))
                meteorology=float(np.sqrt(3)*np.linalg.norm(z[donor,21:]-z[context,21:]))
                lag=float(meta.lag1.iloc[context])
                candidates.append(dict(fold=bundle['fold'],requested_endpoint_AP=target_AP,
                    donor_position=donor,donor_id=int(ids[donor]),context_position=context,context_id=int(ids[context]),
                    context_native_AP=int(labels[context]),distance=float(values[context]),radius=radius,
                    PM_shape_RMS=pm,chemical_RMS=chemical,meteorology_RMS=meteorology,
                    season_difference_days=float(season[donor,context]),
                    context_source_unit=str(meta.source_unit.iloc[context]),donor_source_unit=str(meta.source_unit.iloc[donor]),
                    context_history_event=str(meta.history_source_event.iloc[context]),
                    donor_endpoint_event=str(meta.endpoint_source_event.iloc[donor]),
                    history_level=0 if lag<=35 else 1 if lag<=75 else 2,lag1=lag,
                    past_delta=float(meta.past_delta.iloc[context]),same_past_phase=True,
                    distinct_source_units=True,history_windows_nonoverlapping=True))
        upper=float(np.float32(bundle['preprocessing']['maximum']))
        if upper>bundle['preprocessing']['maximum']:
            upper=float(np.nextafter(np.float32(upper),np.float32(-np.inf)))
        qualified=eligible[target_AP]
        row=dict(fold=bundle['fold'],requested_endpoint_AP=target_AP,quota=int(quota),
            n_native_contexts=len(positions),n_native_calibration_rows=ncal,radius=radius,
            n_eligible_cross_contexts=int(qualified.sum()),
            n_eligible_cross_sources=int(meta.loc[qualified,'source_unit'].nunique()),
            independent_new_real_events=0,
            theoretical_cross_slot_capacity=min(int(quota),int(qualified.sum())),
            n_native_highlag=int(meta.lag1.iloc[positions].gt(75).sum()),
            n_cross_highlag=int((qualified&meta.lag1.gt(75).to_numpy()).sum()),
            n_cross_highlag_with_delta_gt100_geometrically_possible=int((qualified&meta.lag1.gt(75).to_numpy()&((upper-meta.lag1.to_numpy())>100)).sum()))
        for band in range(3):
            lag=meta.lag1.to_numpy();bandmask=lag<=35 if band==0 else ((lag>35)&(lag<=75)) if band==1 else lag>75
            row[f'cross_level{band}_contexts']=int((qualified&bandmask).sum())
        reachability.append(row)
    candidates=pd.DataFrame(candidates)
    if len(candidates):
        candidates=candidates.sort_values(['requested_endpoint_AP','distance','context_id','donor_id'],kind='stable').reset_index(drop=True)
        candidates['distance_rank_within_AP']=candidates.groupby('requested_endpoint_AP').cumcount()
    return dict(calibration=calibration,radius=radius,eligible=eligible,anchor_position=anchor,
        best_distance=best,candidates=candidates,reachability=pd.DataFrame(reachability))


def _balanced_order(frame,rng):
    """History-level then source round robin; no duplicate context until exhausted."""
    if len(frame)==0:return []
    queues={};event_orders={};event_cursor={}
    for level in range(3):
        part=frame.loc[frame.history_level.eq(level)]
        events=sorted(part.context_source_unit.unique().tolist())
        events=[events[i] for i in rng.permutation(len(events))]
        event_orders[level]=events;event_cursor[level]=0
        for event in events:
            queues[(level,event)]=part.loc[part.context_source_unit.eq(event)].sort_values(
                ['distance','context_id','donor_id'],kind='stable').index.tolist()
    level_start=int(rng.integers(0,3));order=[]
    while len(order)<len(frame):
        advanced=False
        for step in range(3):
            level=(level_start+step)%3;events=event_orders[level]
            if not events:continue
            for _ in range(len(events)):
                event=events[event_cursor[level]%len(events)];event_cursor[level]+=1
                queue=queues[(level,event)]
                if queue:
                    order.append(queue.pop(0));advanced=True;break
        if not advanced:break
    assert len(order)==len(frame) and len(set(order))==len(frame)
    return order


def build_slot_plan(bundle,analysis,seed):
    meta=bundle['metadata'];ids=bundle['ids'];labels=bundle['labels'];records=[];queue_records=[]
    upper=np.float32(bundle['preprocessing']['maximum'])
    if float(upper)>bundle['preprocessing']['maximum']:upper=np.nextafter(upper,np.float32(-np.inf))
    for target_AP,quota in enumerate(bundle['quotas']):
        if quota==0:continue
        rng=np.random.default_rng(int(seed)+811+1009*target_AP)
        candidates=analysis['candidates']
        cross=candidates.loc[candidates.requested_endpoint_AP.eq(target_AP)].copy() if len(candidates) else pd.DataFrame()
        order=_balanced_order(cross,rng)
        for rank,index in enumerate(order):
            value=cross.loc[index].to_dict();value.update(seed=int(seed),balanced_candidate_rank=rank,used_as_primary=rank<int(quota))
            queue_records.append(value)
        native_positions=np.flatnonzero(labels==target_AP)
        assert len(native_positions)>0,'A positive quota lacks any native context'
        native_rows=[]
        for position in native_positions:
            lag=float(meta.lag1.iloc[position])
            native_rows.append(dict(context_id=int(ids[position]),donor_id=int(ids[position]),
                context_position=int(position),donor_position=int(position),distance=0.,
                context_source_unit=str(meta.source_unit.iloc[position]),
                history_level=0 if lag<=35 else 1 if lag<=75 else 2))
        native=pd.DataFrame(native_rows)
        native_order=_balanced_order(native,rng)
        for slot_number in range(int(quota)):
            cross_used=slot_number<len(order)
            if cross_used:
                selected=cross.loc[order[slot_number]]
                context=int(selected.context_position);donor=int(selected.donor_position)
                distance=float(selected.distance);candidate_rank=slot_number
                reason=''
            else:
                selected=native.loc[native_order[(slot_number-len(order))%len(native_order)]]
                context=donor=int(selected.context_position);distance=0.;candidate_rank=-1
                reason='no_native_calibration_neighbor' if analysis['reachability'].iloc[target_AP].n_native_calibration_rows==0 else 'eligible_cross_contexts_exhausted'
            lag=float(meta.lag1.iloc[context])
            records.append(dict(slot_id=f"{bundle['fold']}:{int(seed)}:AP{target_AP:03d}:{slot_number:03d}",
                fold=bundle['fold'],seed=int(seed),slot_number=slot_number,requested_endpoint_AP=target_AP,
                context_native_AP=int(labels[context]),donor_endpoint_AP=int(labels[donor]),
                donor_id=int(ids[donor]),donor_position=donor,context_id=int(ids[context]),context_position=context,
                history_start_id=int(ids[context]-WINDOW),history_end_id=int(ids[context]-1),
                context_source_event=str(meta.source_unit.iloc[context]),donor_source_event=str(meta.source_unit.iloc[donor]),
                context_history_event=str(meta.history_source_event.iloc[context]),
                donor_endpoint_event=str(meta.endpoint_source_event.iloc[donor]),
                history_level=0 if lag<=35 else 1 if lag<=75 else 2,lag1=lag,past_delta=float(meta.past_delta.iloc[context]),
                is_cross_AP=bool(cross_used),fallback_native=not bool(cross_used),fallback_reason=reason,
                history_distance=distance,history_radius=analysis['radius'],candidate_rank=candidate_rank,
                generator_float32_upper=float(upper),maximum_possible_delta=float(upper)-lag,
                maximum_noise_attempts=MAX_NOISE_ATTEMPTS,candidate_queue_is_diagnostic_only=True,
                paired_joint_acceptance_required=True,post_rejection_context_change_forbidden=True))
    plan=pd.DataFrame(records)
    assert plan.slot_id.is_unique and len(plan)==int(bundle['quotas'].sum())
    np.testing.assert_array_equal(np.bincount(plan.requested_endpoint_AP,minlength=len(bundle['quotas'])),bundle['quotas'])
    assert (plan.loc[plan.fallback_native,'donor_id']==plan.loc[plan.fallback_native,'context_id']).all()
    assert (plan.donor_endpoint_AP==plan.requested_endpoint_AP).all()
    assert (plan.loc[plan.is_cross_AP,'context_native_AP']!=plan.loc[plan.is_cross_AP,'requested_endpoint_AP']).all()
    return plan,pd.DataFrame(queue_records)


def verify_primary_plan(bundle,analysis,plan):
    for row in plan.itertuples(index=False):
        context=int(row.context_position);donor=int(row.donor_position);target=int(row.requested_endpoint_AP)
        assert bundle['ids'][context]==row.context_id and bundle['ids'][donor]==row.donor_id
        assert bundle['labels'][donor]==target
        if row.is_cross_AP:
            assert analysis['eligible'][target,context]
            assert analysis['anchor_position'][target,context]==donor
            assert row.history_distance<=analysis['radius']
        else:assert context==donor and row.fallback_native
    return True


def generate_plans(out=DEFAULT_OUT):
    out=Path(out).resolve()
    if (out/'context_plan_manifest.json').exists():raise FileExistsError('Refusing to overwrite frozen context plan')
    out.mkdir(parents=True,exist_ok=True)
    (out/'protocol_before_planning.json').write_text(json.dumps(protocol(),ensure_ascii=False,indent=2),encoding='utf-8')
    sources={};fold_results=[]
    for fold in FOLDS:
        bundle=load_training_contexts(fold);sources.update(bundle['source_sha256'])
        analysis=calibrate_and_candidates(bundle)
        folder=out/f'fold_{fold}';folder.mkdir()
        bundle['metadata'].to_csv(folder/'training_context_metadata.csv',index=False)
        analysis['calibration'].to_csv(folder/'leave_source_calibration.csv',index=False)
        analysis['candidates'].to_csv(folder/'qualified_cross_AP_candidates.csv',index=False)
        analysis['reachability'].to_csv(folder/'AP_reachability.csv',index=False)
        (folder/'history_scaler.json').write_text(json.dumps(bundle['scaler'],ensure_ascii=False,indent=2),encoding='utf-8')
        (folder/'preprocessing_replication_audit.json').write_text(json.dumps(bundle['preprocessing_replication_audit'],
            ensure_ascii=False,indent=2),encoding='utf-8')
        np.savez_compressed(folder/'eligibility_matrix.npz',eligible=analysis['eligible'],
            anchor_position=analysis['anchor_position'],best_distance=analysis['best_distance'],
            context_ids=bundle['ids'],context_native_AP=bundle['labels'],
            descriptor=bundle['descriptor'],quotas=bundle['quotas'])
        counts=[]
        for seed in SEEDS:
            plan,queue=build_slot_plan(bundle,analysis,seed)
            assert verify_primary_plan(bundle,analysis,plan)
            plan.to_csv(folder/f'seed_{seed}_primary_plan.csv',index=False)
            queue.to_csv(folder/f'seed_{seed}_candidate_queue_DIAGNOSTIC_ONLY.csv',index=False)
            counts.append(dict(seed=seed,slots=len(plan),cross_AP_primary=int(plan.is_cross_AP.sum()),
                native_fallback=int(plan.fallback_native.sum()),
                highlag_cross=int((plan.is_cross_AP&plan.lag1.gt(75)).sum()),
                highlag_cross_delta_gt100_geometrically_possible=int((plan.is_cross_AP&plan.lag1.gt(75)&plan.maximum_possible_delta.gt(100)).sum()),
                real_source_units_in_primary=int(plan.context_source_event.nunique())))
        fold_results.append(dict(fold=fold,radius=analysis['radius'],
            n_contexts=len(bundle['ids']),finite_native_calibration_rows=int(analysis['calibration'].native_neighbor_exists.sum()),
            APs_without_native_calibration=int(analysis['reachability'].n_native_calibration_rows.eq(0).sum()),
            total_qualified_target_AP_context_pairs=len(analysis['candidates']),seed_plans=counts))
        print(json.dumps(fold_results[-1],ensure_ascii=False),flush=True)
    assert all(sha(path)==digest for path,digest in sources.items())
    manifest=dict(completed=True,new_fits=0,new_generated_rows=0,no_outer_or_test_numeric_targets_read=True,
        all_source_files_unchanged=True,source_sha256=sources,fold_results=fold_results,
        output_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()},
        no_new_independent_real_events=True,candidate_queue_is_not_a_retry_chain=True)
    (out/'context_plan_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-plan',action='store_true')
    parser.add_argument('--print-protocol',action='store_true')
    args=parser.parse_args()
    if args.print_protocol:print(json.dumps(protocol(),ensure_ascii=False,indent=2))
    elif args.run_plan:generate_plans()
    else:parser.error('--run-plan or --print-protocol required; no model fitting is implemented')
