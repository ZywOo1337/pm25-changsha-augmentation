"""Independent feasibility reconstruction; no models fitted or targets beyond train read."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'diagnostics/tail_augmentation_feasibility_20261015'
OLD=ROOT/'outputs/class_consistency_20261013'
SOURCE=ROOT/'data/supplied_data.csv'
PRIMITIVES=['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP']
FULL=PRIMITIVES+['WS','DI','RI_proxy']
HISTORY=['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
FEATURES=FULL[1:]+HISTORY
BANDS=['(75,115]','(115,150]','(150,200]','>200']
SOURCES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    SOURCES[str(path)]=sha(path)
    return json.loads(Path(path).read_text(encoding='utf-8'))
def csv(path):
    SOURCES[str(path)]=sha(path)
    return pd.read_csv(path,float_precision='round_trip')
def same(left,right,tol=1e-10):
    a,b=np.asarray(left),np.asarray(right)
    assert a.shape==b.shape,(a.shape,b.shape)
    if not a.size:return 0.
    if a.dtype.kind in 'OSUb' or b.dtype.kind in 'OSUb':np.testing.assert_array_equal(a,b);return 0.
    error=float(np.max(abs(a-b)));assert error<=tol,error
    return error


def band(pm):return np.select([(pm>75)&(pm<=115),(pm>115)&(pm<=150),(pm>150)&(pm<=200),pm>200],[0,1,2,3],default=-1)
def season(dates):
    months=dates.dt.month.to_numpy()
    return np.select([np.isin(months,[12,1,2]),np.isin(months,[3,4,5]),np.isin(months,[6,7,8])],['DJF','MAM','JJA'],default='SON')


def window_fields(windows):
    frame=pd.DataFrame(windows[:,-1,:],columns=PRIMITIVES)
    frame['WS']=np.hypot(frame.U10,frame.V10);frame['DI']=frame.BLH*frame.WS;frame['RI_proxy']=frame.NO2+frame.MDA8
    pm=windows[:,:,0];frame['PM25_lag1']=pm[:,-2];frame['PM25_lag2']=pm[:,-3];frame['PM25_lag3']=pm[:,-4]
    frame['PM25_past_mean3']=pm[:,-4:-1].mean(1);frame['PM25_past_mean7']=pm[:,:7].mean(1);frame['PM25_past_std7']=pm[:,:7].std(1,ddof=0)
    return frame


def classify(frame,selected,centers,info):
    x=(frame[selected].to_numpy()-np.array(info['feature_minimum']))/np.array(info['feature_span'])
    c=(centers[selected].to_numpy()-np.array(info['feature_minimum']))/np.array(info['feature_span'])
    x=x/np.maximum(np.sqrt(np.sum(x*x,axis=1,keepdims=True)),1e-8)
    c=c/np.maximum(np.sqrt(np.sum(c*c,axis=1,keepdims=True)),1e-8)
    kernel=np.exp(-.5*((frame.PM25.to_numpy()[:,None]-centers.PM25.to_numpy()[None,:])/info['sigma_y'])**2)
    return (kernel*(x@c.T)).argmax(1)


def quality(frame,train,requested):
    if not len(frame):return dict(passed=False,quota_complete=False,n_generated=0,reason='empty generation')
    raw=frame[FULL].to_numpy();y=frame.PM25.to_numpy();ws=np.hypot(frame.U10.to_numpy(),frame.V10.to_numpy())
    result=dict(n_generated=len(frame),quota_complete=len(frame)==requested,finite=bool(np.isfinite(raw).all()),
        corr_pm_di=float(np.corrcoef(y,frame.DI.to_numpy())[0,1]),corr_pm_ri_proxy=float(np.corrcoef(y,frame.RI_proxy.to_numpy())[0,1]),
        peak_exceedance_rate=float((y>train.PM25.max()).mean()),generated_peak=float(y.max()),generated_pm_mean=float(y.mean()),generated_pm_std=float(y.std()),
        identity_WS_max_abs_error=float(np.max(abs(frame.WS.to_numpy()-ws))),
        identity_DI_max_abs_error=float(np.max(abs(frame.DI.to_numpy()-frame.BLH.to_numpy()*ws))),
        identity_RI_max_abs_error=float(np.max(abs(frame.RI_proxy.to_numpy()-frame.NO2.to_numpy()-frame.MDA8.to_numpy()))),
        class_mismatch_rate=float((frame.requested_cluster!=frame.assigned_cluster).mean()),upper_saturation_rate=float((y>=train.PM25.max()*.999).mean()))
    # Sum uses the same associative expression as the original identity checker.
    result['identity_RI_max_abs_error']=float(np.max(abs(frame.RI_proxy.to_numpy()-(frame.NO2.to_numpy()+frame.MDA8.to_numpy()))))
    domain=bool((frame[['PM25','MDA8','NO2','BLH','SLP','SSR','T2m','TP']].to_numpy()>=0).all() and frame.RH.between(0,100).all() and frame.TCC.between(0,1).all())
    result['domain_passed']=domain
    result['passed']=bool(result['quota_complete'] and result['finite'] and domain and result['corr_pm_di']<=0 and result['corr_pm_ri_proxy']>=0
        and result['peak_exceedance_rate']==0 and result['class_mismatch_rate']==0 and result['identity_WS_max_abs_error']<=1e-4
        and result['identity_DI_max_abs_error']<=.02 and result['identity_RI_max_abs_error']<=.001 and result['generated_pm_std']>1e-6)
    for key,value in list(result.items()):
        if isinstance(value,float) and not np.isfinite(value):result[key]=None
    return result


def compare_dict(left,right):
    assert set(left)==set(right),(set(left)^set(right))
    maximum=0.
    for key,value in left.items():
        other=right[key]
        if isinstance(value,float):maximum=max(maximum,same(value,other))
        else:assert value==other,(key,value,other)
    return maximum


def reconstruct_training(fold):
    prep=read(OLD/f'fold_{fold}/fold_preprocessing.json');labels=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv');centers=csv(OLD/f'fold_{fold}/cluster_centers.csv')
    dates=pd.to_datetime(pd.read_csv(SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
    assert dates.is_monotonic_increasing
    frame=pd.read_csv(SOURCE,nrows=int(dates.le(prep['train_end']).sum()),usecols=['Date']+PRIMITIVES,float_precision='round_trip')
    frame['date']=pd.to_datetime(frame.Date.astype(str),format='%Y%m%d');rh_exceeds=int(frame.RH.gt(100).sum());frame.RH=frame.RH.clip(0,100)
    frame['WS']=np.hypot(frame.U10,frame.V10);frame['DI']=frame.BLH*frame.WS;frame['RI_proxy']=frame.NO2+frame.MDA8
    assert len(frame)==prep['n_train'] and str(frame.date.max().date())==prep['train_end']
    assert frame.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    ids=labels.endpoint_id.to_numpy(int);clusters=labels.cluster.to_numpy(int)
    assert len(ids)==len(set(ids))==prep['n_eligible'] and ids.min()>=7 and ids.max()<len(frame)
    np.testing.assert_array_equal(frame.date.iloc[ids].dt.strftime('%Y-%m-%d'),labels.date)
    raw=frame[PRIMITIVES].to_numpy();windows=np.stack([raw[i-7:i+1] for i in ids]);endpoints=window_fields(windows)
    x=endpoints[FEATURES].to_numpy();mean=x.mean(0);std=x.std(0,ddof=0);std=np.where(std<1e-12,1.,std);z=(x-mean)/std
    nearest=[]
    for start in range(0,len(ids),128):
        stop=min(start+128,len(ids));distances=cdist(z[start:stop],z)
        distances[abs(ids[start:stop,None]-ids[None,:])<8]=np.inf;nearest.extend(distances.min(1))
    nearest=np.array(nearest);radius=float(np.quantile(nearest,.95));saved=read(OUT/f'fold_{fold}/distance_scaler.json')
    same(saved['population_mean'],mean);same(saved['population_std'],std);same(saved['fixed_distance_radius'],radius)
    assert saved['existing_RH_clipped_rows']==rh_exceeds and saved['feature_names']==FEATURES and saved['no_current_PM25_in_distance']
    for q,value in saved['nearest_nonoverlap_distance_quantiles'].items():same(value,np.quantile(nearest,float(q)))
    np.testing.assert_array_equal(classify(frame.iloc[ids],prep['selection']['selected'],centers,prep['clustering']),clusters)
    bands=band(endpoints.PM25.to_numpy());seasons=season(frame.date.iloc[ids]);phase=np.sign(windows[:,-2,0]-windows[:,-4,0]).astype(int)
    anchors=np.flatnonzero(bands>=0);neighbors={};records=[];winds=windows[:,:,9:11]
    for pos in anchors:
        pool=anchors[anchors!=pos];counts={'initial_tail_neighbors':len(pool)}
        tests=[('same_season',lambda q:seasons[q]==seasons[pos]),('same_AP_cluster',lambda q:clusters[q]==clusters[pos]),
            ('same_concentration_band',lambda q:bands[q]==bands[pos]),('nonoverlapping_8day',lambda q:abs(ids[q]-ids[pos])>=8),
            ('fixed_training_radius',lambda q:np.sqrt(np.sum((z[q]-z[pos])**2,1))<=radius),
            ('eight_day_wind_alignment',lambda q:np.sum(winds[q]*winds[pos][None,:,:],axis=2).min(1)>=-1e-12),('past_PM_phase',lambda q:phase[q]==phase[pos])]
        for name,condition in tests:
            mask=condition(pool);counts[name+'_rejected']=int((~mask).sum());pool=pool[mask];counts[name+'_remaining']=len(pool)
        distance=np.sqrt(np.sum((z[pool]-z[pos])**2,1));order=np.lexsort((ids[pool],distance))[:3];neighbors[pos]=(pool[order],distance[order])
        records.append(dict(anchor_position=int(pos),parent_anchor_id=int(ids[pos]),date=str(frame.date.iloc[ids[pos]].date()),AP_cluster=int(clusters[pos]),
            concentration_band=BANDS[bands[pos]],season=str(seasons[pos]),past_PM_phase=int(phase[pos]),fixed_distance_radius=radius,
            nearest_neighbor_count=len(order),pairable=bool(len(order)),**counts))
    expected=pd.DataFrame(records);stored=csv(OUT/f'fold_{fold}/neighbor_support.csv')
    for name in expected.columns:same(stored[name],expected[name])
    quotas=read(OLD/f'fold_{fold}/quota_capped_inverse.json')
    eligible_counts=np.bincount(clusters,minlength=len(quotas['eligible_counts']));np.testing.assert_array_equal(eligible_counts,quotas['eligible_counts'])
    return dict(train=frame,raw=raw,ids=ids,clusters=clusters,windows=windows,anchors=anchors,neighbors=neighbors,
        bands=bands,seasons=seasons,phase=phase,centers=centers,prep=prep,support=expected,scaler=saved,radius=radius,
        ap_counts=np.array(quotas['ap_counts']),eligible_counts=eligible_counts)


def run():
    base=read(OUT/'feasibility_integrity_audit.json');assert base['completed'] and base['status']=='passed'
    protocol=read(OUT/'protocol_before_generation.json');assert protocol['protocol']['source_train_prefix_only']
    assert all(sha(path)==value for path,value in base['source_sha256'].items())
    assert all(sha(path)==value for path,value in base['additional_source_sha256'].items())
    initial=read(OUT/'feasibility_integrity_audit_initial_generation.json')
    trace_plan=read(OUT/'post_generation_trace_plan.json')
    assert trace_plan['initial_generation_audit_sha256']==sha(OUT/'feasibility_integrity_audit_initial_generation.json')
    for path,value in base['output_sha256'].items():assert sha(path)==value,(path,value,sha(path))
    # Core-generation NPZ is preserved during subsequent trace export, so the
    # original output manifest remains independently verifiable.
    for path,value in initial['output_sha256'].items():
        path=Path(path);actual=path.parent/'windows_generation_original.npz' if path.name=='windows.npz' else path
        # The original note was explicitly extended with supplemental results;
        # all original numeric CSV/JSON and archived NPZ are immutable.
        if path.name=='简短结论.md':continue
        assert sha(actual)==value,(actual,value,sha(actual))
    traces=csv(OUT/'physical_trajectory_trace.csv');cap_saved=csv(OUT/'combined_AP_capacity_audit.csv')
    strict_saved=csv(OUT/'physics_and_capacity_summary.csv')
    trace_addendum=read(OUT/'post_generation_trace_audit.json');assert trace_addendum['status']=='passed'
    assert trace_addendum['original_data_windows_parents_lambda_AP_unchanged'] and trace_addendum['no_model_fits']
    summaries=csv(OUT/'generation_summary.csv');all_support=csv(OUT/'all_fold_neighbor_support.csv');quality_table=csv(OUT/'quality_summary.csv')
    assert len(summaries)==9 and len(quality_table)==45
    runs=[];caps=[];windows_max=fields_max=quality_max=0.;support_tables=[]
    for fold in ['main','historical_2020','historical_2021']:
        d=reconstruct_training(fold);support_tables.append(d['support'].assign(fold=fold));raw=d['raw'];ids=d['ids'];train=d['train']
        for seed in [42,2026,3407]:
            folder=OUT/f'fold_{fold}'/f'seed_{seed}';candidate=csv(folder/'tail_candidates_diagnostic.csv');accepted=csv(folder/'tail_accepted_diagnostic.csv')
            assert 'context_id' not in candidate and 'context_id' not in accepted
            with np.load(folder/'windows.npz',allow_pickle=False) as stored:payload={key:stored[key].copy() for key in stored.files}
            with np.load(folder/'windows_generation_original.npz',allow_pickle=False) as original:
                for key in original.files:np.testing.assert_array_equal(payload[key],original[key])
            SOURCES[str(folder/'windows.npz')]=sha(folder/'windows.npz');SOURCES[str(folder/'windows_generation_original.npz')]=sha(folder/'windows_generation_original.npz')
            trace_row=traces.loc[traces.fold.eq(fold)&traces.seed.eq(seed)];assert len(trace_row)==1
            assert trace_row.iloc[0].initial_npz_sha256==trace_row.iloc[0].backup_sha256==sha(folder/'windows_generation_original.npz')
            assert trace_row.iloc[0].supplemented_npz_sha256==sha(folder/'windows.npz')
            rng=np.random.default_rng(seed+31015);mixed=[];metadata=[];anchor_dates=[];neighbor_dates=[]
            for pos in d['anchors']:
                choices,distances=d['neighbors'][pos]
                if not len(choices):continue
                choice=int(rng.integers(len(choices)));neighbor=int(choices[choice]);lam=float(rng.uniform(.1,.3));anchor_id=int(ids[pos]);neighbor_id=int(ids[neighbor])
                mixed.append((1-lam)*d['windows'][pos]+lam*d['windows'][neighbor])
                metadata.append(dict(parent_anchor_id=anchor_id,parent_neighbor_id=neighbor_id,mix_lambda=lam,requested_cluster=int(d['clusters'][pos]),
                    concentration_band=BANDS[d['bands'][pos]],season=str(d['seasons'][pos]),past_PM_phase=int(d['phase'][pos]),neighbor_rank=choice+1,
                    neighbor_pool_size=len(choices),neighbor_distance=float(distances[choice]),parent_id_distance=abs(anchor_id-neighbor_id),
                    minimum_daily_wind_dot=float(np.sum(d['windows'][pos,:,9:11]*d['windows'][neighbor,:,9:11],axis=1).min()),
                    recommended_sample_weight=.25,history_source='mixed_window',generator_kind='local_full_window_convex_interpolation'))
                anchor_dates.append(train.date.iloc[anchor_id-7:anchor_id+1].dt.strftime('%Y-%m-%d').to_numpy());neighbor_dates.append(train.date.iloc[neighbor_id-7:neighbor_id+1].dt.strftime('%Y-%m-%d').to_numpy())
            mixed=np.asarray(mixed).reshape(-1,8,18);windows_max=max(windows_max,same(payload['primitive_windows'],mixed,tol=0.))
            np.testing.assert_array_equal(payload['primitive_names'],PRIMITIVES)
            np.testing.assert_array_equal(payload['anchor_parent_dates'],np.asarray(anchor_dates));np.testing.assert_array_equal(payload['neighbor_parent_dates'],np.asarray(neighbor_dates))
            for name,expected in [('window_WS',np.hypot(mixed[:,:,9],mixed[:,:,10])),('window_DI',mixed[:,:,3]*np.hypot(mixed[:,:,9],mixed[:,:,10])),('window_RI_proxy',mixed[:,:,2]+mixed[:,:,1])]:
                assert name in payload,(name,payload.keys());fields_max=max(fields_max,same(payload[name],expected))
            expected=window_fields(mixed);meta=pd.DataFrame(metadata);meta['assigned_cluster']=classify(expected,d['prep']['selection']['selected'],d['centers'],d['prep']['clustering'])
            meta['AP_accepted']=meta.assigned_cluster.eq(meta.requested_cluster);expected=pd.concat([expected,meta],axis=1)
            assert len(candidate)==len(expected) and candidate.parent_anchor_id.is_unique
            for name in expected.columns:fields_max=max(fields_max,same(candidate[name],expected[name]))
            for npz_name,col in [('parent_anchor_ids','parent_anchor_id'),('parent_neighbor_ids','parent_neighbor_id'),('mix_lambda','mix_lambda'),('requested_AP_cluster','requested_cluster'),('assigned_AP_cluster','assigned_cluster'),('AP_accepted','AP_accepted'),('concentration_band','concentration_band'),('season','season')]:same(payload[npz_name],candidate[col])
            expected_accepted=expected.loc[meta.AP_accepted].reset_index(drop=True)
            assert len(accepted)==len(expected_accepted)
            for name in expected_accepted.columns:fields_max=max(fields_max,same(accepted[name],expected_accepted[name]))
            assert candidate.mix_lambda.between(.1,.3).all() and candidate.parent_id_distance.ge(8).all()
            assert candidate.minimum_daily_wind_dot.ge(-1e-12).all() and candidate.neighbor_distance.le(d['radius']).all()
            np.testing.assert_array_equal(band(candidate.PM25.to_numpy()),np.array([BANDS.index(value) for value in candidate.concentration_band]))
            assert (candidate.PM25.to_numpy()<=np.maximum(raw[candidate.parent_anchor_id.to_numpy(int),0],raw[candidate.parent_neighbor_id.to_numpy(int),0])+1e-12).all()
            source=csv(OLD/f'fold_{fold}'/f'seed_{seed}/class_and_moments/final/synthetic.csv')
            parent_windows=np.stack([raw[i-7:i+1] for i in source.context_id.to_numpy(int)]);history=window_fields(parent_windows)
            for name in HISTORY:source[name]=history[name].to_numpy()
            parent=source.rename(columns={'context_id':'legacy_parent_context_id'});combined_expected=pd.concat([parent,expected_accepted],ignore_index=True)
            combined=csv(folder/'parent_plus_tail_diagnostic.csv');assert len(combined)==len(combined_expected) and 'context_id' not in combined
            fields_max=max(fields_max,same(combined[FULL+HISTORY],combined_expected[FULL+HISTORY]))
            np.testing.assert_array_equal(combined.iloc[:len(parent)].legacy_parent_context_id,source.context_id)
            q=read(folder/'quality_audit.json')
            q_expected=dict(tail_only_selected_set=quality(accepted,train,len(accepted)),tail_only_pairable_plan=quality(accepted,train,len(candidate)),
                parent_only=quality(parent,train,len(parent)),parent_plus_tail_selected_set=quality(combined,train,len(combined)),
                parent_plus_tail_pairable_plan=quality(combined,train,len(parent)+len(candidate)))
            for scope,value in q_expected.items():quality_max=max(quality_max,compare_dict(value,q[scope]))
            audit=read(folder/'generation_audit.json');assert audit['pairable_anchors']==len(candidate) and audit['AP_accepted']==len(accepted)
            assert audit['eligible_real_tail_anchors']==len(d['anchors']) and audit['unpaired_anchors']==int((~d['support'].pairable).sum())
            assert audit['AP_rejected']==len(candidate)-len(accepted)
            assert audit['tail_only_original_qualification_passed']==q_expected['tail_only_pairable_plan']['passed']
            assert audit['parent_plus_tail_original_qualification_passed']==q_expected['parent_plus_tail_pairable_plan']['passed']
            row=summaries.loc[summaries.fold.eq(fold)&summaries.seed.eq(seed)];assert len(row)==1
            for name in ['pairable_anchors','eligible_real_tail_anchors','unpaired_anchors','AP_accepted','AP_rejected','tail_only_original_qualification_passed','parent_plus_tail_original_qualification_passed']:assert row.iloc[0][name]==audit[name]
            old_counts=np.bincount(parent.requested_cluster.to_numpy(int),minlength=len(d['ap_counts']));tail_counts=np.bincount(accepted.requested_cluster.to_numpy(int),minlength=len(d['ap_counts']))
            for c in range(len(old_counts)):
                storedcap=cap_saved.loc[cap_saved.fold.eq(fold)&cap_saved.seed.eq(seed)&cap_saved.AP_cluster.eq(c)]
                assert len(storedcap)==1;storedcap=storedcap.iloc[0]
                assert storedcap.old_training_AP_Ni==d['ap_counts'][c] and storedcap.eligible_training_Ni==d['eligible_counts'][c]
                assert storedcap.old_parent_quota==old_counts[c] and storedcap.accepted_tail_count==tail_counts[c] and storedcap.combined_count==old_counts[c]+tail_counts[c]
                assert storedcap.old_cap_floor3Ni==3*d['ap_counts'][c] and storedcap.eligible_cap_floor3Ni==3*d['eligible_counts'][c]
                assert bool(storedcap.old_cap_exceeded)==bool(old_counts[c]+tail_counts[c]>3*d['ap_counts'][c])
                assert bool(storedcap.eligible_cap_exceeded)==bool(old_counts[c]+tail_counts[c]>3*d['eligible_counts'][c])
                caps.append(dict(fold=fold,seed=seed,cluster=c,ap_count=int(d['ap_counts'][c]),eligible_count=int(d['eligible_counts'][c]),old_GAN_count=int(old_counts[c]),accepted_tail_count=int(tail_counts[c]),
                    combined_count=int(old_counts[c]+tail_counts[c]),old_saved_AP_cap=int(np.floor(3*d['ap_counts'][c])),eligible_cap=int(3*d['eligible_counts'][c]),
                    within_old_saved_AP_cap=bool(old_counts[c]+tail_counts[c]<=3*d['ap_counts'][c]),within_eligible_cap=bool(old_counts[c]+tail_counts[c]<=3*d['eligible_counts'][c])))
            cap_pass=bool(np.all(old_counts+tail_counts<=3*d['ap_counts']))
            strict_pass=bool(q_expected['tail_only_pairable_plan']['passed'] and q_expected['parent_plus_tail_pairable_plan']['passed'] and cap_pass)
            strict_row=strict_saved.loc[strict_saved.fold.eq(fold)&strict_saved.seed.eq(seed)];assert len(strict_row)==1
            assert bool(strict_row.iloc[0].strict_tail_and_append_physics_and_old_cap_passed)==strict_pass
            runs.append(dict(fold=fold,seed=seed,real_tail_anchors=len(d['anchors']),pairable_plan=len(candidate),AP_accepted=len(accepted),AP_rejected=len(candidate)-len(accepted),unpaired_anchors=int((~d['support'].pairable).sum()),
                tail_original_physics_passed=q_expected['tail_only_pairable_plan']['passed'],append_original_physics_passed=q_expected['parent_plus_tail_pairable_plan']['passed'],append_class_cap_passed=cap_pass,
                append_all_original_physics_and_old_cap_passed=q_expected['parent_plus_tail_pairable_plan']['passed'] and cap_pass,
                strict_tail_and_append_physics_and_old_cap_passed=strict_pass,
                real_gt150=int((train.PM25.iloc[ids]>150).sum()),real_gt200=int((train.PM25.iloc[ids]>200).sum()),old_GAN_gt150=int((parent.PM25>150).sum()),old_GAN_gt200=int((parent.PM25>200).sum()),
                tail_gt150=int((accepted.PM25>150).sum()),tail_gt200=int((accepted.PM25>200).sum())))
    reconstructed=pd.concat(support_tables,ignore_index=True)
    for name in reconstructed.columns:same(all_support[name],reconstructed[name])
    cap_table=pd.DataFrame(caps);cap_table.to_csv(OUT/'independent_class_cap_counts.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(runs).to_csv(OUT/'independent_run_quality.csv',index=False,encoding='utf-8-sig')
    assert all(sha(path)==value for path,value in SOURCES.items())
    report=dict(verified=True,audit_code_sha256=sha(__file__),sources_sha256=SOURCES,no_prediction_fit=True,no_classifier_fit=True,no_GAN_fit=True,
        no_validation_or_test_target_parse=True,Date_only_inventory_then_real_train_prefix_read=True,all_recorded_old_sources_unchanged=True,
        n_runs=9,primitive_window_cells_max_error=windows_max,derived_history_and_trace_max_error=fields_max,independent_original_quality_max_error=quality_max,
        training_radius_and_all_sequential_neighbor_filter_counts_exact=True,seed_neighbor_ranking_and_lambdas_exact=True,source_parent_windows_continuous_and_nonoverlapping=True,
        entire_eight_day_18_field_shared_lambda_verified=True,wind_alignment_all_8_days_verified=True,history_phase_uses_tminus1_minus_tminus3_only=True,
        no_current_PM25_distance_input=True,derived_WS_DI_RI_and_PM_std_recomputed=True,no_single_context_id_or_anchor_history_refill=True,
        original_generation_NPZ_SHA_preserved_and_core_arrays_unchanged=True,AP_reclassification_and_no_refill_verified=True,
        quota_selected_size_vs_pairable_plan_distinguished=True,strict_original_physics_uses_pairable_plan=True,
        old_saved_class_cap_source='quota_capped_inverse.json ap_counts (full train AP counts), floor(3*Nc); eligible cap also reported separately',
        all_runs=runs,tail_physics_qualified_runs=sum(v['tail_original_physics_passed'] for v in runs),
        appended_physics_qualified_runs=sum(v['append_original_physics_passed'] for v in runs),
        appended_original_physics_and_old_class_cap_qualified_runs=sum(v['append_all_original_physics_and_old_cap_passed'] for v in runs),
        strict_tail_and_append_physics_and_old_cap_qualified_runs=sum(v['strict_tail_and_append_physics_and_old_cap_passed'] for v in runs),
        strict_qualification_requires_both_tail_only_and_appended_physics_and_old_saved_class_cap=True,
        any_failure_or_missing_neighbor_hidden=False,quality_qualification_is_not_prediction_benefit=True,
        limitations=['Local convex interpolation is a method extension, not the disclosure GAN or new independent observations.',
                    'Old accepted_physics passing alone does not check whether old per-AP 3*Nc quota is exceeded.',
                    'Train-only correlation directions are statistical constraints, not conservation or chemical kinetics.',
                    'Formal fitting requires a predeclared replacement/remaining-capacity budget and chronological validation.',
                    'No synthetic endpoint can exceed its parents; rare-event support remains limited to genuine training episodes.'])
    (OUT/'independent_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['verified','n_runs','primitive_window_cells_max_error','derived_history_and_trace_max_error','independent_original_quality_max_error',
        'tail_physics_qualified_runs','appended_physics_qualified_runs','appended_original_physics_and_old_class_cap_qualified_runs','strict_tail_and_append_physics_and_old_cap_qualified_runs','all_runs']},ensure_ascii=False))


if __name__=='__main__':run()
