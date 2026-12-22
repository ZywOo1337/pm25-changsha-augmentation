"""Independent clock, joint-bank qualification, and model replay audit.

No fitting and no observations outside the capped development prefix.
"""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import joblib
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import run_experiment  # initializes sklearn before torch on this Windows host
import torch
import aligned_reference_pipeline_20261021 as ref
from audit_forecast_trajectory_20261025 import independent_data
from audit_forecast_repair_20261024 import segment_metrics
from pm25_evaluation import scores

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_joint_segments_20261026'
REVIEW=ROOT/'diagnostics/forecast_joint_clip_review_20261026'
ENV=['MDA8','NO2','BLH','RH','U10','V10']
STATE=['PM25']+ENV+['WS','DI','RI_proxy']
SEEDS=[42,2026,3407]

def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def state(raw):
    raw=np.asarray(raw,float);p=raw[:,18:22].sum(1)/4;e=raw[:,22:28]
    ws=np.hypot(e[:,4],e[:,5])
    return np.column_stack([p,e,ws,e[:,2]*ws,e[:,0]+e[:,1]])

def ap_labels(s,meta,info,centers):
    ix=[STATE.index(c) for c in meta['selected']]
    minimum=np.asarray(info['feature_minimum']);span=np.asarray(info['feature_span'])
    a=(s[:,ix]-minimum)/span;c=(centers[meta['selected']].to_numpy()-minimum)/span
    a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
    c/=np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-8)
    similarity=np.exp(-.5*((s[:,0,None]-centers.PM25.to_numpy()[None,:])/info['sigma_y'])**2)*(a@c.T)
    return similarity.argmax(1)

def data():
    dates,days,hourly,hours,target,complete,_,paired,_=independent_data()
    archive=ref.read_prefix(ref.REF/'长沙.csv').set_index('Date')
    weather=ref.read_prefix(ref.OLD/'长沙.csv').set_index('Date')
    daily=pd.DataFrame(index=days)
    daily['MDA8']=archive.MDA8_published_end.to_numpy()
    daily['NO2']=archive.NO2_archived_mean.to_numpy()
    for v in ['BLH','RH','U10','V10']:daily[v]=weather[v].to_numpy()
    daily['RH']=daily.RH.clip(0,100)
    x=np.full((len(days),18),np.nan);future=np.full((len(days),10),np.nan)
    for i,day in enumerate(days):
        stamps=pd.date_range(day-pd.Timedelta(hours=26),day-pd.Timedelta(hours=3),freq='h')
        h=hourly.reindex(stamps).to_numpy()
        # A whole historical window must lie within the available archive.
        # Internal missing hours retain their positions and may form partial means.
        if stamps[0]>=hourly.index[0] and stamps[-1]<=hourly.index[-1]:
            for block in range(4):
                for city in range(3):
                    a=h[block*6:block*6+6,city]
                    if np.isfinite(a).sum()>=4:x[i,block*3+city]=np.nanmean(a)
        lag=day-pd.Timedelta(days=2)
        if lag in daily.index:x[i,12:]=daily.loc[lag,ENV]
        if complete[i]:future[i,:4]=hours[i].reshape(4,6).mean(1)
        future[i,4:]=daily.loc[day,ENV]
    phase=2*np.pi*(days.dayofyear.to_numpy()-1)/365.25
    known=np.c_[np.sin(phase),np.cos(phase)]
    return dates,days,hours,target,complete,paired,x,known,np.c_[x,future]

def bank_check(fd,seed,route,b,meta):
    dest=fd/f'seed_{seed}'/route;qa=js(dest/'qualification.json')
    info=js(fd/'AP.json');centers=pd.read_csv(fd/'AP_centers.csv',float_precision='round_trip')
    with np.load(dest/'generation.npz',allow_pickle=False) as z:g={k:z[k] for k in z.files}
    scaled=(b['raw']-b['minimum'])/b['span']
    nx=NearestNeighbors(n_neighbors=1).fit(scaled[:,:18]);nj=NearestNeighbors(n_neighbors=1).fit(scaled)
    requested=np.repeat(np.arange(len(b['quotas'])),b['quotas'])
    rng=np.random.default_rng(seed+632026);parent_candidates=[];noise=[]
    for label in requested:
        parent_candidates.append(rng.choice(np.flatnonzero(b['labels']==label),64,replace=True))
        noise.append(rng.normal(size=(64,8)).astype(np.float32))
    parents=np.asarray(parent_candidates);noise=np.asarray(noise)
    np.testing.assert_array_equal(g['candidate_condition_positions'],parents)
    np.testing.assert_array_equal(g['candidate_noise'],noise)
    np.testing.assert_array_equal(g['quota_requested_classes'],requested)
    a=g['candidate_joint'];assert len(a)==len(requested)*64
    labels=np.repeat(requested,64);ss=(a-b['minimum'])/b['span']
    assigned=ap_labels(state(a),meta,info,centers)
    dx=nx.kneighbors(ss[:,:18])[0][:,0];dj=nj.kneighbors(ss)[0][:,0]
    good=np.isfinite(a).all(1)&((ss>=-1e-6)&(ss<=1+1e-6)).all(1)&(assigned==labels)&(dx>1e-6)&(dx<=meta['input_NN_max'])&(dj<=meta['joint_NN_max'])
    np.testing.assert_array_equal(good,g['candidate_pass'])
    grid=good.reshape(-1,64);has=grid.any(1);selected=np.flatnonzero(has)*64+grid.argmax(1)[has]
    np.testing.assert_array_equal(g['selected_flat_indices'],selected)
    accepted=a[selected];accepted_lab=labels[selected];accepted_parents=parents.ravel()[selected]
    np.testing.assert_allclose(g['accepted_joint'],accepted,rtol=0,atol=0)
    np.testing.assert_array_equal(g['requested_class'],accepted_lab)
    np.testing.assert_array_equal(g['matched_real_positions'],accepted_parents)
    np.testing.assert_array_equal(g['known'],b['known'][accepted_parents])
    # Exact primitive domains, independent from generator's physical map.
    positive=list(range(12))+[12,13,14]+list(range(18,25))
    assert (a[:,positive]>=0).all() and ((a[:,[15,25]]>=0)&(a[:,[15,25]]<=100)).all()
    counts=np.bincount(accepted_lab,minlength=len(b['quotas']));realcounts=np.bincount(b['labels'],minlength=len(b['quotas']))
    quota_complete=np.array_equal(counts,b['quotas']);qualified=False
    if len(accepted) and np.all(counts>0):
        real=state(b['raw']);synth=state(accepted);w=realcounts[accepted_lab]/counts[accepted_lab];w/=w.sum()
        std=np.maximum(real.std(0),1e-5);mu=w@synth
        meanerr=float(np.max(abs(mu-real.mean(0))/std))
        xmean=float(np.max(abs(w@accepted[:,:18]-b['raw'][:,:18].mean(0))/np.maximum(b['raw'][:,:18].std(0),1e-5)))
        cov=lambda j:float(w@((synth[:,0]-mu[0])*(synth[:,j]-mu[j]))/(std[0]*std[j]))
        vr=sum(realcounts[k]/len(real)*np.var(real[b['labels']==k,0]) for k in range(len(counts)))
        vg=sum(realcounts[k]/len(real)*np.var(synth[accepted_lab==k,0]) for k in range(len(counts)))
        ratio=float(np.sqrt(vg/max(vr,1e-8)))
        for key,value in [('mean_max_standardized_error',meanerr),('withinclass_PM_std_ratio',ratio),('natural_cov_DI',cov(8)),('natural_cov_RI',cov(9))]:
            np.testing.assert_allclose(qa[key],value,rtol=1e-10,atol=1e-10)
        if 'input_mean_max_standardized_error' in qa:np.testing.assert_allclose(qa['input_mean_max_standardized_error'],xmean,rtol=1e-10,atol=1e-10)
        qualified=bool(quota_complete and meanerr<=.5 and xmean<=.5 and .5<=ratio<=2 and cov(8)<=.01 and cov(9)>=-.01)
    assert bool(qa['quota_complete'])==bool(quota_complete) and bool(qa['qualified'])==qualified
    assert qa['accepted']==len(accepted) and qa['requested']==len(requested)
    assert qa['strict_trigger']==meta['strict_trigger']
    assert qa['strict_admitted_rows']==(len(accepted) if qualified and meta['strict_trigger'] else 0)
    assert qa['mechanism_admitted_rows']==(len(accepted) if qualified else 0)
    assert js(dest/'training_complete.json')['model_sha256']==sha(dest/'model.pt')
    # Replay the mathematical MLP independently from the production G class.
    checkpoint=torch.load(dest/'model.pt',weights_only=False);p=checkpoint['generator'];ix=np.linspace(0,len(a)-1,min(41,len(a)),dtype=int)
    pp=parents.ravel()[ix];ll=labels[ix];zz=noise.reshape(-1,8)[ix]
    t=torch.cat([torch.tensor(b['known'][pp],dtype=torch.float32),p['embedding.weight'][ll],torch.tensor(zz)],1)
    t=torch.relu(t@p['net.0.weight'].T+p['net.0.bias']);t=torch.relu(t@p['net.2.weight'].T+p['net.2.bias'])
    t=(t@p['net.4.weight'].T+p['net.4.bias']+p['means'][ll])*p['span']+p['minimum']
    cols=[]
    for j in range(28):
        c=t[:,j]
        if j in positive:c=p['span'][j]*torch.nn.functional.softplus(c/p['span'][j],beta=20)
        if j in [15,25]:c=c.clamp(0,100)
        cols.append(c)
    replay=torch.stack(cols,1).numpy();diff=float(np.max(abs(replay-a[ix])))
    np.testing.assert_allclose(replay,a[ix],rtol=1e-5,atol=1e-3)
    return dict(fold=meta['fold'],seed=seed,route=route,qualified=qualified,accepted=len(accepted),candidates=len(a),candidate_mask_verified=True,strict_admitted_rows=qa['strict_admitted_rows'],generator_sampled_replay_max_difference=diff)

def check_evaluation(predictions):
    met=pd.read_csv(OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip')
    saved_events=pd.read_csv(OUT/'events.csv',dtype={'fold':str},float_precision='round_trip')
    checked_events=0;maxdiff=0.
    for row in met.to_dict('records'):
        g=predictions[(predictions.seed==row['seed'])&(predictions.arm==row['arm'])]
        if row['fold']!='pooled':g=g[g.fold==row['fold']]
        g=g.sort_values('date').reset_index(drop=True)
        col={'all_available':'evaluable','complete24':'complete24','common834':'common834'}[row['scope']]
        mask=g[col].to_numpy(bool);m=segment_metrics(g,mask)
        for key,value in m.items():
            if key not in row or isinstance(value,str):continue
            if value is None:assert pd.isna(row[key])
            else:
                diff=abs(float(row[key])-float(value));assert diff<1e-8,(row['arm'],row['seed'],row['fold'],row['scope'],key)
                maxdiff=max(maxdiff,diff)
        ids=np.flatnonzero(mask);groups=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1);expected=[]
        for segment,ix in enumerate(groups):
            sc=g.iloc[ix];_,ee=scores(sc.date,sc.reference_pm25,sc.predicted_pm25,reference_kind='archive_hourly_aggregate',day_window='D01 through D+1 00')
            for e in ee:
                e.update(segment=segment,segment_start=sc.date.iloc[0],segment_end=sc.date.iloc[-1],boundary_censored=e['observed_start']==sc.date.iloc[0] or e['observed_end']==sc.date.iloc[-1])
                expected.append(e)
        saved=saved_events[(saved_events.arm==row['arm'])&(saved_events.seed==row['seed'])&(saved_events.fold==row['fold'])&(saved_events.scope==row['scope'])].reset_index(drop=True)
        assert len(saved)==len(expected)
        for i,e in enumerate(expected):
            for key,value in e.items():
                actual=saved.loc[i,key]
                if value is None:assert pd.isna(actual)
                elif isinstance(value,str):assert str(actual)==value
                elif isinstance(value,(bool,np.bool_)):assert bool(actual)==bool(value)
                else:assert abs(float(actual)-float(value))<1e-8
            checked_events+=1
    peaks=pd.read_csv(OUT/'fixed_five_peaks.csv',float_precision='round_trip')
    for row in peaks.itertuples():
        g=predictions[(predictions.arm==row.arm)&(predictions.seed==row.seed)]
        observed=g[g.date==row.anchor_date].iloc[0]
        np.testing.assert_allclose([row.reference_at_anchor,row.prediction_at_anchor],[observed.reference_pm25,observed.predicted_pm25],equal_nan=True,rtol=0,atol=1e-9)
        q=pd.Timestamp(row.anchor_date);w=g[g.date.between(str((q-pd.Timedelta(days=5)).date()),str((q+pd.Timedelta(days=5)).date()))&g.predicted_pm25.notna()]
        top=w.loc[w.predicted_pm25.idxmax()]
        assert row.window_max_prediction_date==top.date and abs(row.window_max_prediction-top.predicted_pm25)<1e-9
        if pd.isna(row.reference_at_anchor):assert pd.isna(row.window_max_offset_from_anchor_days) and not row.reference_anchor_available
        else:assert row.window_max_offset_from_anchor_days==(pd.Timestamp(str(top.date))-q).days
    maxima=pd.read_csv(OUT/'global_maxima.csv',dtype={'fold':str},float_precision='round_trip')
    for row in maxima.itertuples():
        g=predictions[(predictions.arm==row.arm)&(predictions.seed==row.seed)&(predictions.fold==row.fold)]
        a=g[g.evaluable&g.reference_pm25.notna()];r=a.loc[a.reference_pm25.idxmax()]
        p=g[g.predicted_pm25.notna()];rpred=p.loc[p.predicted_pm25.idxmax()]
        assert row.reference_max_date==r.date and row.predicted_max_date==rpred.date
        np.testing.assert_allclose([row.reference_max,row.prediction_at_reference_max,row.predicted_max],[r.reference_pm25,r.predicted_pm25,rpred.predicted_pm25],rtol=0,atol=1e-9)
        assert row.global_max_offset_days==(pd.Timestamp(str(rpred.date))-pd.Timestamp(str(r.date))).days
    return dict(metric_groups=len(met),metric_max_difference=maxdiff,event_rows=checked_events,fixed_peak_rows=len(peaks),global_maxima_rows=len(maxima))

def main():
    assert js(OUT/'completion.json')['completed']
    protected=js(OUT/'protected_sources.json');assert all(sha(p)==h for p,h in protected.items())
    dates,days,hours,target,complete,paired,x,known,joint=data()
    feature_names=js(OUT/'feature_names.json');xx=np.c_[x,known]
    saved=pd.read_csv(OUT/'compact_features.csv',float_precision='round_trip')
    assert list(saved.columns)==feature_names
    np.testing.assert_allclose(saved,xx,rtol=0,atol=1e-10,equal_nan=True)
    # Actual production-feature mutation checks use independently rebuilt x as
    # expectation; the production feature builder is not used to create truth.
    import forecast_joint_segments_20261026 as production
    frame=ref.read_prefix(ref.OLD/'长沙.csv')
    archive=ref.read_prefix(ref.REF/'长沙.csv')
    frame['MDA8']=archive.MDA8_published_end
    frame['NO2']=archive.NO2_archived_mean
    frame['RH']=frame.RH.clip(0,100)
    with np.load(production.prior.rec.SRC,allow_pickle=False) as z:
        assert z['dates'].tolist()==dates.tolist()
        rawpm=z['hourly'][:,:,:,z['fields'].tolist().index('PM2.5')].reshape(-1,3)
    mutations=0
    for date in ['2018-12-01','2019-09-21','2021-01-05']:
        i=int(np.flatnonzero(dates==date)[0])
        for fill in [np.nan,987654.321]:
            pp=rawpm.copy();pp[i*24-2:]=fill
            ff=frame.copy();ff.loc[i-1:,ENV]=fill
            np.testing.assert_allclose(production.compact(pp,ff)[i],x[i],rtol=0,atol=1e-10,equal_nan=True)
            mutations+=1
    ready=np.isfinite(x[:,:12]).any(1)
    predictions=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    ledger=js(OUT/'fit_ledger.json');banks=[];folds=[];maxdiff=0.;replays=0
    oldcal=pd.read_csv(OUT/'calendar_manifest.csv',float_precision='round_trip')
    assert oldcal.date.tolist()==dates.tolist()
    for name,cut,start,stop in ref.FOLDS:
        fd=OUT/f'fold_{name}';meta=js(fd/'metadata.json')
        with np.load(fd/'training_bundle.npz',allow_pickle=False) as z:b={k:z[k] for k in z.files}
        train=np.flatnonzero(np.isfinite(joint).all(1)&(dates<=cut)&(days+pd.Timedelta(hours=24)<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        np.testing.assert_array_equal(b['calendar_ids'],train)
        np.testing.assert_allclose(b['raw'],joint[train],rtol=0,atol=1e-10)
        np.testing.assert_allclose(b['known'],known[train],rtol=0,atol=0)
        np.testing.assert_allclose(b['minimum'],joint[train].min(0),rtol=0,atol=1e-10)
        np.testing.assert_allclose(b['span'],np.maximum(np.ptp(joint[train],axis=0),1e-8),rtol=0,atol=1e-10)
        counts=np.bincount(b['labels']);B=1-np.mean((counts-counts.mean())**2)/counts.mean()**2
        assert abs(meta['B']-B)<1e-12 and meta['strict_trigger']==bool(B<.6)
        # Recreate inverse quotas with stable largest-remainder ordering.
        ideal=int(.3*len(train))*(1/counts)/(1/counts).sum();q=np.floor(ideal).astype(int)
        order=np.argsort(-(ideal-q),kind='stable');q[order[:int(.3*len(train))-q.sum()]]+=1
        np.testing.assert_array_equal(b['quotas'],q)
        sc=(b['raw']-b['minimum'])/b['span']
        for key,v in [('input_NN_max',sc[:,:18]),('joint_NN_max',sc)]:
            nn=NearestNeighbors(n_neighbors=2).fit(v);nn_dist=nn.kneighbors()[0][:,0]
            # Explicit pairwise self exclusion on an evenly-spaced subset.
            for j in np.linspace(0,len(v)-1,13,dtype=int):
                distance=np.sqrt(np.sum((v-v[j])**2,axis=1));distance[j]=np.inf
                assert abs(distance.min()-nn_dist[j])<1e-7
            assert abs(meta[key]-2*np.quantile(nn_dist,.95))<1e-12
        for seed in SEEDS:
            for route in ['no_cov','phys']:banks.append(bank_check(fd,seed,route,b,meta))
            a=fd/f'seed_{seed}'/'no_cov';c=fd/f'seed_{seed}'/'phys'
            aa=torch.load(a/'initial_state.pt',weights_only=False);bb=torch.load(c/'initial_state.pt',weights_only=False)
            assert all(torch.equal(aa[k][v],bb[k][v]) for k in aa for v in aa[k])
            assert js(a/'training_complete.json')['random_plan_sha256']==js(c/'training_complete.json')['random_plan_sha256']
        ev=np.flatnonzero((dates>=start)&(dates<=stop));infer=ev[ready[ev]]
        for item in [r for r in ledger if str(r['fold'])==name]:
            arm=item['arm'];seed=item['seed'];route='phys' if arm.endswith('phys') else 'no_cov'
            path=Path(item.get('path',item.get('model_path','')));digest=item.get('sha256',item.get('model_sha256'))
            assert path.is_file() and digest==sha(path);model=joblib.load(path)
            assert item.get('columns')==feature_names
            assert item['training_ids_sha256']==hashlib.sha256(train.tobytes()).hexdigest()
            assert item['training_artifact_sha256']==sha(item['training_artifact'])
            with threadpool_limits(limits=2):p=np.maximum(model.predict(xx[infer]),0.)
            expected=np.full(len(ev),np.nan);expected[ready[ev]]=p
            g=predictions[(predictions.fold==name)&(predictions.arm==arm)&(predictions.seed==seed)].sort_values('date')
            assert g.date.tolist()==dates[ev].tolist()
            np.testing.assert_allclose(g.reference_pm25,target[ev],rtol=1e-12,atol=1e-10,equal_nan=True)
            np.testing.assert_allclose(g.predicted_pm25,expected,rtol=0,atol=1e-9,equal_nan=True)
            maxdiff=max(maxdiff,float(np.nanmax(abs(g.predicted_pm25.to_numpy()-expected))))
            np.testing.assert_array_equal(g.input_available,ready[ev])
            assert g.strict_trigger.eq(meta['strict_trigger']).all()
            if not meta['strict_trigger']:
                assert g.strict_policy_added_rows.eq(0).all()
                assert g.policy_kind.eq('forced_mechanism_ablation').all()
            for field,mask in [('evaluable',paired&np.isfinite(target)&ready),('complete24',paired&np.isfinite(target)&ready&complete)]:
                np.testing.assert_array_equal(g[field],mask[ev])
            np.testing.assert_array_equal(g.common834,(paired&np.isfinite(target)&ready&oldcal.old834_evaluable.to_numpy())[ev])
            if arm!='real_compact':
                qa=js(fd/f'seed_{seed}'/route/'qualification.json')
                assert item['added_rows']==qa['mechanism_admitted_rows']
                if not qa['qualified']:assert path==fd/'real_compact.joblib'
                else:
                    with np.load(fd/f'seed_{seed}'/route/'generation.npz') as z:a=z['accepted_joint'];cc=z['known'];parents=z['matched_real_positions']
                    truth=joint[train,18:22].mean(1)
                    sx=np.c_[a[:,:18],cc] if arm.startswith('GAN') else xx[train[parents]]
                    sy=a[:,18:22].mean(1) if arm.startswith('GAN') else truth[parents]
                    with np.load(path.with_suffix('.training.npz')) as z:
                        np.testing.assert_allclose(z['x'],np.r_[xx[train],sx],rtol=0,atol=1e-10)
                        np.testing.assert_allclose(z['y'],np.r_[truth,sy],rtol=0,atol=1e-10)
                        np.testing.assert_allclose(z['weights'],np.r_[np.ones(len(train)),np.full(len(a),.3*len(train)/len(a))],rtol=0,atol=0)
            replays+=1
        folds.append(dict(fold=name,training_rows=len(train),last_label=str(dates[train[-1]]),last_target_stamp=str(days[train[-1]]+pd.Timedelta(hours=24)),B=float(B),strict_trigger=bool(B<.6)))
    evaluation=check_evaluation(predictions)
    result=dict(passed=True,numeric_cap=ref.CAP,training_folds=folds,bank_checks=banks,model_arm_replays=replays,prediction_max_difference=maxdiff,
      input_features_reconstructed=True,future_state_recomputed=True,input_NN_self_exclusion_verified=True,paired_initial_parameters_and_random_plan_verified=True,
      forbidden_input_mutation_checks=mutations,missing_reference_date_does_not_gate_inference=True,
      strict_expansion_all_zero=all(b['strict_admitted_rows']==0 for b in banks),old_sources_unchanged=True,
      primary_eligible_days=int((paired&np.isfinite(target)&ready&((dates>='2018-03-01')&(dates<=ref.CAP))).sum()),
      evaluation=evaluation,limitation='Operational3hPM/24henvironment latency and archived timezone unverified; prior developmentyears reused; mechanism ablation outside strict Btrigger; no independent-generalization claim')
    REVIEW.mkdir(exist_ok=True,parents=True);dump(REVIEW/'independent_review.json',result);dump(OUT/'independent_bank_and_model_verification.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');torch.set_num_threads(1);main()
