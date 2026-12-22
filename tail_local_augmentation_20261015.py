"""Training-prefix-only local full-window tail augmentation feasibility prototype.

Importing this module reads/writes nothing. It neither fits predictors/classifiers
nor changes old data, models, qualification rules, or experiment outputs.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'data/supplied_data.csv'
OLD=ROOT/'outputs/class_consistency_20261013'
OUT=ROOT/'diagnostics/tail_augmentation_feasibility_20261015'
FOLDS=('main','historical_2020','historical_2021')
SEEDS=(42,2026,3407)
PRIMITIVES=('PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10',
    'U100','V100','U500','V500','U850','V850','TP')
FULL_NAMES=(*PRIMITIVES,'WS','DI','RI_proxy')
HISTORY=('PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7')
FEATURES=(*FULL_NAMES[1:],*HISTORY)
BANDS=('(75,115]','(115,150]','(150,200]','>200')
HASHES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_json(path):
    path=Path(path);HASHES[str(path)]=sha(path)
    return json.loads(path.read_text(encoding='utf-8'))
def read_csv(path):
    path=Path(path);HASHES[str(path)]=sha(path)
    return pd.read_csv(path,float_precision='round_trip')
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def season(month):
    month=np.asarray(month)
    return np.select([np.isin(month,[12,1,2]),np.isin(month,[3,4,5]),np.isin(month,[6,7,8])],['DJF','MAM','JJA'],default='SON')


def concentration_band(pm):
    pm=np.asarray(pm,float)
    return np.select([(pm>75)&(pm<=115),(pm>115)&(pm<=150),(pm>150)&(pm<=200),pm>200],[0,1,2,3],default=-1)


def window_features(windows):
    """Recompute endpoint identities and six past-PM fields from raw 8x18 rows."""
    windows=np.asarray(windows,dtype=np.float64)
    if windows.ndim!=3 or windows.shape[1:]!=(8,18):raise ValueError('expected (n,8,18) primitive windows')
    endpoint=windows[:,-1,:]
    frame=pd.DataFrame(endpoint,columns=PRIMITIVES)
    frame['WS']=np.hypot(frame.U10.to_numpy(),frame.V10.to_numpy())
    frame['DI']=frame.BLH.to_numpy()*frame.WS.to_numpy()
    frame['RI_proxy']=frame.NO2.to_numpy()+frame.MDA8.to_numpy()
    pm=windows[:,:,0]
    frame['PM25_lag1']=pm[:,-2];frame['PM25_lag2']=pm[:,-3];frame['PM25_lag3']=pm[:,-4]
    frame['PM25_past_mean3']=pm[:,-4:-1].mean(axis=1)
    frame['PM25_past_mean7']=pm[:,:7].mean(axis=1)
    frame['PM25_past_std7']=pm[:,:7].std(axis=1,ddof=0)
    return frame


def training_radius(scaled,ids):
    """95th percentile of all eligible real nearest nonoverlapping distances."""
    from scipy.spatial.distance import cdist
    nearest=np.empty(len(ids),dtype=float)
    for start in range(0,len(ids),256):
        end=min(start+256,len(ids))
        distances=cdist(scaled[start:end],scaled,metric='euclidean')
        distances[np.abs(ids[start:end,None]-ids[None,:])<8]=np.inf
        nearest[start:end]=distances.min(axis=1)
    assert np.isfinite(nearest).all()
    return float(np.quantile(nearest,.95)),nearest


def prepare_training(fold,ex):
    prep=read_json(OLD/f'fold_{fold}/fold_preprocessing.json')
    labels=read_csv(OLD/f'fold_{fold}/eligible_training_clusters.csv')
    centers=read_csv(OLD/f'fold_{fold}/cluster_centers.csv')
    dates=pd.to_datetime(pd.read_csv(SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
    assert dates.is_monotonic_increasing
    nrows=int(dates.le(prep['train_end']).sum())
    train=pd.read_csv(SOURCE,nrows=nrows,usecols=['Date',*PRIMITIVES],float_precision='round_trip')
    train['date']=pd.to_datetime(train.Date.astype(str),format='%Y%m%d')
    source_rh_exceedances=int(train.RH.gt(100).sum())
    train=ex.engineer(train).reset_index(drop=True)
    assert train.date.max()==pd.Timestamp(prep['train_end']) and len(train)==prep['n_train']
    assert train.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    ids=labels.endpoint_id.to_numpy(int);clusters=labels.cluster.to_numpy(int)
    assert len(ids)==prep['n_eligible'] and len(np.unique(ids))==len(ids) and ids.min()>=7
    assert np.array_equal(train.iloc[ids].date.dt.strftime('%Y-%m-%d').to_numpy(),labels.date.to_numpy())
    assert prep['primitives']==list(PRIMITIVES) and prep['predictors']==list(FULL_NAMES[1:])
    np.testing.assert_allclose(train[list(FULL_NAMES)].min().to_numpy(),prep['full_minimum'],rtol=0,atol=1e-8)
    np.testing.assert_allclose(train[list(FULL_NAMES)].max().to_numpy()-train[list(FULL_NAMES)].min().to_numpy(),prep['full_span'],rtol=0,atol=1e-8)
    selected=prep['selection']['selected'];info=prep['clustering']
    np.testing.assert_array_equal(ex.classify_generated(train.iloc[ids],selected,centers,info),clusters)
    raw=train[list(PRIMITIVES)].to_numpy(float)
    windows=np.stack([raw[i-7:i+1] for i in ids])
    endpoints=window_features(windows)
    x=endpoints[list(FEATURES)].to_numpy(float)
    mean,std=x.mean(axis=0),x.std(axis=0,ddof=0);constant=std<1e-12;std=np.where(constant,1.,std)
    scaled=(x-mean)/std
    radius,nearest=training_radius(scaled,ids)
    bands=concentration_band(endpoints.PM25.to_numpy());seasons=season(train.iloc[ids].date.dt.month.to_numpy())
    phase=np.sign(windows[:,-2,0]-windows[:,-4,0]).astype(int)
    scaler=dict(feature_names=list(FEATURES),population_mean=mean.tolist(),population_std=std.tolist(),
        constant_columns=np.flatnonzero(constant).tolist(),n_real_rows=len(ids),no_current_PM25_in_distance=True,
        existing_RH_clipped_rows=source_rh_exceedances,history_std_ddof=0,
        fixed_distance_radius=radius,radius_quantile=.95,radius_population='all eligible training endpoints',
        radius_neighbor_exclusions='self and absolute endpoint ID gap<8',
        nearest_nonoverlap_distance_quantiles={str(q):float(np.quantile(nearest,q)) for q in (.0,.5,.9,.95,1.)})
    return dict(train=train,prep=prep,labels=labels,centers=centers,ids=ids,clusters=clusters,windows=windows,
        scaled=scaled,bands=bands,seasons=seasons,phase=phase,selected=selected,info=info,scaler=scaler,radius=radius)


def neighbor_support(data):
    ids,labels,bands,seasons,phase=(data[k] for k in ('ids','clusters','bands','seasons','phase'))
    anchors=np.flatnonzero(bands>=0)
    winds=data['windows'][:,:,9:11]
    records,neighbors=[],{}
    for pos in anchors:
        pool=anchors[anchors!=pos];counts={'initial_tail_neighbors':len(pool)}
        conditions=(('same_season',lambda q:seasons[q]==seasons[pos]),
                    ('same_AP_cluster',lambda q:labels[q]==labels[pos]),
                    ('same_concentration_band',lambda q:bands[q]==bands[pos]),
                    ('nonoverlapping_8day',lambda q:abs(ids[q]-ids[pos])>=8),
                    ('fixed_training_radius',lambda q:np.sqrt(np.sum((data['scaled'][q]-data['scaled'][pos])**2,axis=1))<=data['radius']),
                    ('eight_day_wind_alignment',lambda q:np.einsum('nkd,kd->nk',winds[q],winds[pos]).min(axis=1)>=-1e-12),
                    ('past_PM_phase',lambda q:phase[q]==phase[pos]))
        for name,check in conditions:
            mask=check(pool)
            counts[name+'_rejected']=int((~mask).sum());pool=pool[mask];counts[name+'_remaining']=len(pool)
        distance=np.sqrt(np.sum((data['scaled'][pool]-data['scaled'][pos])**2,axis=1))
        order=np.lexsort((ids[pool],distance))[:3]
        chosen=pool[order]
        neighbors[pos]=(chosen,distance[order])
        record=dict(anchor_position=int(pos),parent_anchor_id=int(ids[pos]),date=str(data['train'].date.iloc[ids[pos]].date()),
            AP_cluster=int(labels[pos]),concentration_band=BANDS[bands[pos]],season=str(seasons[pos]),
            past_PM_phase=int(phase[pos]),fixed_distance_radius=data['radius'],nearest_neighbor_count=len(chosen),pairable=bool(len(chosen)),**counts)
        records.append(record)
    return anchors,neighbors,pd.DataFrame(records)


def generate(fold,seed,data,anchors,neighbors,support,ex,joint):
    folder=OUT/f'fold_{fold}'/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed+31015)
    mixed,records,anchor_dates,neighbor_dates=[],[],[],[]
    train,ids,windows=data['train'],data['ids'],data['windows']
    for pos in anchors:
        choices,distances=neighbors[pos]
        if not len(choices):continue
        choice=int(rng.integers(len(choices)));neighbor=int(choices[choice]);lam=float(rng.uniform(.1,.3))
        a,n=windows[pos],windows[neighbor]
        mixed.append((1-lam)*a+lam*n)
        dot=np.einsum('kd,kd->k',a[:,9:11],n[:,9:11])
        records.append(dict(parent_anchor_id=int(ids[pos]),parent_neighbor_id=int(ids[neighbor]),mix_lambda=lam,
            requested_cluster=int(data['clusters'][pos]),assigned_cluster=-1,concentration_band=BANDS[data['bands'][pos]],
            season=str(data['seasons'][pos]),past_PM_phase=int(data['phase'][pos]),neighbor_rank=choice+1,
            neighbor_pool_size=len(choices),neighbor_distance=float(distances[choice]),
            parent_id_distance=int(abs(ids[pos]-ids[neighbor])),minimum_daily_wind_dot=float(dot.min()),
            recommended_sample_weight=.25,history_source='mixed_window',generator_kind='local_full_window_convex_interpolation'))
        anchor_dates.append(train.date.iloc[ids[pos]-7:ids[pos]+1].dt.strftime('%Y-%m-%d').to_numpy())
        neighbor_dates.append(train.date.iloc[ids[neighbor]-7:ids[neighbor]+1].dt.strftime('%Y-%m-%d').to_numpy())
    mixed=np.asarray(mixed,dtype=np.float64).reshape(-1,8,18)
    frame=window_features(mixed)
    if len(frame):
        metadata=pd.DataFrame(records)
        metadata['assigned_cluster']=ex.classify_generated(frame,data['selected'],data['centers'],data['info'])
        metadata['AP_accepted']=metadata.requested_cluster.eq(metadata.assigned_cluster)
        frame=pd.concat([frame,metadata],axis=1)
    else:
        for name in ('parent_anchor_id','parent_neighbor_id','mix_lambda','requested_cluster','assigned_cluster','AP_accepted','concentration_band','season','past_PM_phase','recommended_sample_weight','history_source'):
            frame[name]=pd.Series(dtype=object)
    accepted=frame.loc[frame.AP_accepted.astype(bool)].copy().reset_index(drop=True)
    frame.to_csv(folder/'tail_candidates_diagnostic.csv',index=False)
    accepted.to_csv(folder/'tail_accepted_diagnostic.csv',index=False)
    np.savez_compressed(folder/'windows.npz',primitive_windows=mixed,primitive_names=np.asarray(PRIMITIVES),
        parent_anchor_ids=frame.parent_anchor_id.to_numpy(dtype=int),parent_neighbor_ids=frame.parent_neighbor_id.to_numpy(dtype=int),
        mix_lambda=frame.mix_lambda.to_numpy(dtype=float),requested_AP_cluster=frame.requested_cluster.to_numpy(dtype=int),
        assigned_AP_cluster=frame.assigned_cluster.to_numpy(dtype=int),AP_accepted=frame.AP_accepted.to_numpy(dtype=bool),
        concentration_band=frame.concentration_band.to_numpy(dtype=str),season=frame.season.to_numpy(dtype=str),
        anchor_parent_dates=np.asarray(anchor_dates,dtype='U10').reshape(-1,8),neighbor_parent_dates=np.asarray(neighbor_dates,dtype='U10').reshape(-1,8))
    source=OLD/f'fold_{fold}'/f'seed_{seed}'/'class_and_moments/final/synthetic.csv'
    parent=read_csv(source)
    assert parent.context_id.between(7,len(train)-1).all()
    parent_windows=np.stack([train[list(PRIMITIVES)].to_numpy(float)[i-7:i+1] for i in parent.context_id.to_numpy(int)])
    parent_history=window_features(parent_windows)
    for name in HISTORY:parent[name]=parent_history[name].to_numpy()
    parent=parent.rename(columns={'context_id':'legacy_parent_context_id'})
    parent['history_source']='observed_legacy_parent_context';parent['generator_kind']='parent_epoch100_GAN'
    parent['recommended_sample_weight']=.25
    combined=pd.concat([parent,accepted],ignore_index=True)
    combined.to_csv(folder/'parent_plus_tail_diagnostic.csv',index=False)
    quality=dict(tail_only_selected_set=joint.accepted_physics(accepted,train,len(accepted)),
        tail_only_pairable_plan=joint.accepted_physics(accepted,train,len(frame)),
        parent_only=joint.accepted_physics(parent,train,len(parent)),
        parent_plus_tail_selected_set=joint.accepted_physics(combined,train,len(combined)),
        parent_plus_tail_pairable_plan=joint.accepted_physics(combined,train,len(parent)+len(frame)))
    tail_pass=bool(quality['tail_only_pairable_plan']['passed'])
    append_pass=bool(quality['parent_plus_tail_pairable_plan']['passed'])
    audit=dict(fold=fold,seed=seed,eligible_real_tail_anchors=len(anchors),pairable_anchors=len(frame),
        unpaired_anchors=int((~support.pairable).sum()),AP_accepted=len(accepted),AP_rejected=len(frame)-len(accepted),
        n_parent_GAN=len(parent),tail_only_original_qualification_passed=tail_pass,
        parent_plus_tail_original_qualification_passed=append_pass,
        diagnostic_only=True,prediction_model_fits=0,classifier_fits=0,GAN_fits=0,
        no_single_context_id_in_new_tail=True,history_never_refilled_from_anchor=True,
        suggested_per_row_weight=.25,no_refill=True,source_train_end=data['prep']['train_end'],
        fixed_training_only_distance_radius=data['radius'],
        finite_mixed_windows=bool(np.isfinite(mixed).all()),full_8day_raw_window_shape=list(mixed.shape),
        weight_coefficient_shared_across_all_dates_and_all18_fields=True,
        both_parent_windows_continuous=True,pairing_same_season_AP_band=True,
        windows_nonoverlapping_within_each_pair=True,eight_day_wind_dot_minimum_ge_minus1e12=True,
        same_past_PM_phase_without_current_PM=True,
        synthetic_dates_are_not_independent_observed_dates=True,
        convex_interpolation_does_not_exceed_parent_endpoint_or_training_peak=True,
        covariance_signs_are_statistical_priors_not_chemical_conservation=True)
    # Independent reconstruction from the recorded IDs/lambda verifies all cells.
    if len(frame):
        raw=train[list(PRIMITIVES)].to_numpy(float)
        rebuild=np.stack([(1-r.mix_lambda)*raw[r.parent_anchor_id-7:r.parent_anchor_id+1]+r.mix_lambda*raw[r.parent_neighbor_id-7:r.parent_neighbor_id+1]
                          for r in frame.itertuples()])
        np.testing.assert_array_equal(mixed,rebuild)
        np.testing.assert_array_equal(window_features(mixed)[list(FULL_NAMES)+list(HISTORY)].to_numpy(),frame[list(FULL_NAMES)+list(HISTORY)].to_numpy())
        assert frame.parent_anchor_id.nunique()==len(frame) and not (frame.parent_anchor_id==frame.parent_neighbor_id).any()
        assert frame.mix_lambda.between(.1,.3).all() and frame.parent_id_distance.ge(8).all()
        assert frame.minimum_daily_wind_dot.ge(-1e-12).all()
        assert frame.neighbor_distance.le(data['radius']).all()
        max_parent=np.maximum(train.PM25.iloc[frame.parent_anchor_id.to_numpy(int)].to_numpy(),train.PM25.iloc[frame.parent_neighbor_id.to_numpy(int)].to_numpy())
        assert (frame.PM25.to_numpy()<=max_parent+1e-12).all()
        assert np.array_equal(concentration_band(frame.PM25.to_numpy()),np.asarray([BANDS.index(v) for v in frame.concentration_band]))
    audit['all_recorded_convex_cells_and_derived_features_exact']=True
    dump(folder/'quality_audit.json',quality);dump(folder/'generation_audit.json',audit)
    print(json.dumps(dict(fold=fold,seed=seed,pairable=len(frame),accepted=len(accepted),tail_pass=tail_pass,append_pass=append_pass),ensure_ascii=False),flush=True)
    return audit,quality


def main():
    import run_experiment as ex  # sklearn before torch on this host.
    import full_environment_gan as joint
    assert list(joint.PRIMITIVES)==list(PRIMITIVES) and list(joint.FULL_NAMES)==list(FULL_NAMES)
    OUT.mkdir(parents=True,exist_ok=True)
    for path in [SOURCE,Path(__file__).resolve(),ROOT/'run_experiment.py',ROOT/'full_environment_gan.py']:
        HASHES[str(path)]=sha(path)
    protocol=dict(folds=list(FOLDS),seeds=list(SEEDS),source_train_prefix_only=True,old_AP_preprocessing_labels_and_centers_reused=True,
        neighbor_distance_features=list(FEATURES),distance_standardization='eligible real training population mean/std ddof0; no current PM25',
        anchor='each eligible training PM25>75 endpoint once if a legal neighbor exists',
        pair_conditions=['same DJF/MAM/JJA/SON','same saved AP cluster','same fixed PM band','endpoint id separation>=8',
            '26-feature standardized distance<=training-only fixed radius',
            'each of 8 paired daily U10/V10 dot products>=-1e-12','sign(PM[t-1]-PM[t-3]) identical three-state'],
        distance_radius_rule='95th percentile of nearest nonoverlap neighbor distance over ALL eligible training rows; exclude self and abs(id gap)<8; no current target used',
        concentration_bands=list(BANDS),nearest_neighbor_count=3,nearest_tie_break='distance then endpoint ID',
        neighbor_choice='uniform over nearest min(3,n legal)',rng='numpy default_rng(seed+31015)',
        lambda_distribution='Uniform(.1,.3), anchor coefficient 1-lambda',window='t-7..t 8 daily rows',raw_fields=list(PRIMITIVES),
        preprocessing='reuse existing RH clipping to [0,100] before primitive mixing; no new repairs',
        derive='WS=hypot(U10,V10); DI=BLH*WS; RI=NO2+MDA8; six PM histories from mixed previous7',
        AP_acceptance='reclassify endpoint using unchanged old selected fields/centers/kernel; reject mismatch; no refill',
        global_quality='unchanged full_environment_gan.accepted_physics; selected-size and pairable-plan both reported; strict qualification uses pairable-plan',
        weight_advice=.25,predictor_fits=0,classifier_fits=0,GAN_fits=0,no_new28_or38_features=True,
        not_GAN_or_strict_disclosure_replication=True,no_new_independent_observations=True,
        covariance_signs_not_chemical_conservation=True,convex_samples_cannot_exceed_parent_or_training_extremes=True)
    frozen=OUT/'protocol_before_generation.json'
    if frozen.exists():raise FileExistsError('Use fresh diagnostic output; old frozen generation must not be overwritten.')
    dump(frozen,dict(protocol=protocol,source_sha256=HASHES))
    audits,quality_rows,supports=[] ,[],[]
    for fold in FOLDS:
        data=prepare_training(fold,ex)
        folder=OUT/f'fold_{fold}';folder.mkdir(exist_ok=False)
        anchors,neighbors,support=neighbor_support(data)
        support.to_csv(folder/'neighbor_support.csv',index=False);dump(folder/'distance_scaler.json',data['scaler'])
        supports.append(support.assign(fold=fold))
        for seed in SEEDS:
            audit,quality=generate(fold,seed,data,anchors,neighbors,support,ex,joint);audits.append(audit)
            for scope,values in quality.items():quality_rows.append(dict(fold=fold,seed=seed,scope=scope,**values))
    pd.DataFrame(audits).to_csv(OUT/'generation_summary.csv',index=False)
    pd.DataFrame(quality_rows).to_csv(OUT/'quality_summary.csv',index=False)
    pd.concat(supports,ignore_index=True).to_csv(OUT/'all_fold_neighbor_support.csv',index=False)
    summary=pd.DataFrame(audits)[['fold','seed','eligible_real_tail_anchors','pairable_anchors','unpaired_anchors','AP_accepted','AP_rejected','tail_only_original_qualification_passed','parent_plus_tail_original_qualification_passed']]
    note=['新增训练期局部整窗凸插值扩充可行性验收：同季、AP簇、浓度段，非重叠父窗口，8日风向同向与既往PM变化相位一致后，最近3邻居中随机选1条混合。全程0预测模型/0classifier/0GAN拟合。','',
        summary.to_markdown(index=False),'',
        '所有候选及完整8×18窗口均保留。AP不一致拒绝，无邻居或拒绝不补足；严格资格沿用旧物化门槛，tail-only和append parent分别评估，失败集合只用于诊断，不可当作合格训练数据。',
        '', '6个PM历史特征来自混合窗口，不能按anchor回填。建议单行权重0.25仅为后续候选，本轮未训练。此流程是新增局部插值，属于方法扩展；不是GAN、不是严格交底书复现、不是新增独立观测。凸插值不创造超出父样本的极值；统计协方差方向不能等同完整化学守恒。']
    (OUT/'简短结论.md').write_text('\n'.join(note),encoding='utf-8')
    assert all(sha(p)==h for p,h in HASHES.items())
    dump(OUT/'feasibility_integrity_audit.json',dict(status='passed',completed=True,n_generation_runs=9,
        no_prediction_model_fit=True,no_classifier_fit=True,no_GAN_fit=True,no_validation_or_test_values_loaded=True,
        old_sources_unchanged=True,source_sha256=HASHES,
        tail_qualified_runs=sum(a['tail_only_original_qualification_passed'] for a in audits),
        appended_qualified_runs=sum(a['parent_plus_tail_original_qualification_passed'] for a in audits),
        output_sha256={str(p):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='feasibility_integrity_audit.json'}))


if __name__=='__main__':main()
