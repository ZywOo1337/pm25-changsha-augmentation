"""Joint historical/future segment GAN pilot; fixed causal forecast inputs only.

This is a compact patent-inspired variant, not a strict disclosure replication.
Future joint fields are output labels. Synthetic inputs are generated, not copied.
"""
from pathlib import Path
import json,hashlib,sys,shutil,time
import numpy as np
import pandas as pd
import run_experiment as ex
import joblib,torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import forecast_trajectory_20261025 as prior
from audit_patent_core_20261020 import AP_CONFIG
from class_consistency_losses import APClassConsistency
from physics import exact_quotas

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_joint_segments_20261026'
ENV=['MDA8','NO2','BLH','RH','U10','V10']
STATE=['PM25']+ENV+['WS','DI','RI_proxy']
SEEDS=[42,2026,3407]
CFG=dict(noise_dim=8,hidden=64,batch_size=128,warmup_epochs=20,adversarial_epochs=80,
         critic_steps=3,learning_rate=2e-4,gradient_penalty=10.,moment_weight=5.,
         physics_weight=.2,peak_weight=.2,class_weight=.2,torch_threads=1)
ARMS=['real_compact','GAN_no_cov','GAN_phys','D_no_cov','D_phys']
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def compact(pm,frame):
    rows=[]
    for i in range(len(frame)):
        end=i*24-3;start=end-23
        a=pm[start:end+1] if start>=0 else np.full((24,3),np.nan)
        # Four oldest-to-newest six-hour means, separately by city; retain NaN.
        b=a.reshape(4,6,3);count=np.isfinite(b).sum(1)
        mean=np.divide(np.nansum(b,axis=1),count,out=np.full((4,3),np.nan),where=count>=4)
        env=frame.loc[i-2,ENV].to_numpy(float) if i>=2 else np.full(6,np.nan)
        rows.append(np.r_[mean.ravel(),env])
    return np.asarray(rows)

def calendar(dates):
    p=2*np.pi*(pd.to_datetime(dates).dayofyear.to_numpy()-1)/365.25
    return np.column_stack([np.sin(p),np.cos(p)])

def future_state(z):
    """Raw generated 28 primitives -> same-day future10 research state."""
    y=z[:,18:22].mean(1);env=z[:,22:28]
    if torch.is_tensor(z):
        ws=torch.sqrt(env[:,4].square()+env[:,5].square()+1e-12)
        return torch.cat([y[:,None],env,ws[:,None],(env[:,2]*ws)[:,None],(env[:,0]+env[:,1])[:,None]],1)
    ws=np.hypot(env[:,4],env[:,5])
    return np.column_stack([y,env,ws,env[:,2]*ws,env[:,0]+env[:,1]])

def load():
    dates,pm,stamps,frame,sets,cal,hours=prior.load()
    x=compact(pm,frame);known=calendar(dates)
    future=np.full((len(dates),10),np.nan)
    full=np.isfinite(hours).all(1)
    future[full,:4]=hours[full].reshape(-1,4,6).mean(2)
    future[:,4:]=frame[ENV].to_numpy(float)
    return dates,pm,frame,cal,hours,x,known,np.column_stack([x,future])

def prepare():
    OUT.mkdir(exist_ok=False)
    protocol=dict(status='frozen_before_training',date='2026-10-26',numeric_cap=prior.daily.CAP,
      task='D00 issue subsequent24h, source D01..D+1 00, no target-day measured inputs',
      inputs='12 threecity PM means in4 sixhour blocks ending issue-3h;6 local environment primitives at lag2; known dayofyear sin/cos;20 forecaster columns',
      generated='28 joint primitives:18 historical input +4 future6hPMmeans +6 future environmental primitives. Calendar and AP class are conditions; AP class never a forecaster input.',
      clocks='3hPM and24h daily environmental buffers are unverified operational assumptions; cap2021-02-21.',
      physical='Nonnegative PM,MDA8,NO2,BLH;RH[0,100];WS/DI/RI recomputed. Soft covariance of futurePM dailymean with SAME futureDI<=.01 andRI>=-.01, trainingpopulationstd. No hourlyDI claims or conservation claim.',
      training='same complete28 primitive cohort for real andGAN. Every label source <=fold cutoff23:00. Complete future only a fit criterion, never inference criterion. Forecast HGB permitsNaN and requires any historical PM at inference.',
      AP='same training-only correlation/VIF and GaussianPM*cosenvironment AP machinery, on future10state. B<.6 strict expansion trigger. Fixed .3 inverse-frequency quota. Ifnottriggered strict policy0 rows; train banks as separately labelled forced mechanism ablations.',
      generation='new jointG andD64 units; calendar2+class8+noise8; natural empirical classfrequency training. 20warmup classmean reconstruction then80adversarial; no per-real-row reconstruction in adversarial phase because there is no paired history condition. Same initialization,batches,noise forphys/no_cov.',
      config=CFG,seeds=SEEDS,folds=prior.daily.FOLDS,arms=ARMS,
      weights='each real1; allsynthetic .3N total, each equal. Matched realduplicates are sameclass/calendar-conditioned RNG source of acceptedjoint draws, samemass; not nearest neighbor and no parentmass equivalence claim.',
      qualification='finite/domain/exactderived; all28 within trainingmin/max; predictedAPclassmatch; inputNNdistance>1e-6 and<=2x95pct realleaveoneout; jointNN<=2x95pct realleaveoneout. Bank quotaexact; naturalreweight class meanmaxz<=.5; PMwithinclassstd ratio[.5,2]; naturalfutureDI/RI covariance sign. Allthresholds fixed before scoring. Anyfail wholebank0admitted.',
      evaluation='Full1089 calendar retained; same1036 available dailyrefs primary,904complete24 sensitivity,834historical common. Three seeds allreported; oldmodels untouched. Peakdates fixed5, misses,false,timing,all/high/ordinaryerrors. Repeated development years.',
      adoption='All9physbanksqualify, trueXdiversity, overall>=2% andhigh>=5%better vsrealcompact,nocov,andmatchedduplicate; ordinary<=1%worse,miss/false/timingnotworse; nofoldhigh>5%worse. Strictnottriggered case cannotclaim fullpatent gain; mechanismonly.',
      innovation='existing GAN,jointgeneration,andresidual ideas; no algorithmic novelty claimed',
      limitations=['RI=NO2daily+MDA8 mixedoperator proxy','weather CTGAN fitting scope unknown','No future numerical weather products','archived timezone/latency unknown'])
    dump(OUT/'protocol_before_training.json',protocol)
    protected=[Path(__file__),Path(prior.__file__),prior.rec.SRC,Path(prior.daily.__file__),prior.daily.prior.OLD/'长沙.csv']+[prior.daily.prior.REF/f'{c}.csv' for c in prior.daily.prior.CITIES]
    dump(OUT/'protected_sources.json',{str(p):sha(p) for p in protected})
    snap=OUT/'code_snapshot';snap.mkdir();shutil.copy2(__file__,snap/Path(__file__).name)
    dates,pm,frame,cal,hours,x,known,joint=load();cal.to_csv(OUT/'calendar_manifest.csv',index=False)
    cols=[f'{c}_block{b}' for b in range(4) for c in ['CS','XT','ZZ']]+[f'env_{c}_lag2' for c in ENV]+['known_doy_sin','known_doy_cos']
    pd.DataFrame(np.c_[x,known],columns=cols).to_csv(OUT/'compact_features.csv',index=False);dump(OUT/'feature_names.json',cols)
    checks=[]
    for i in np.linspace(10,len(dates)-1,9,dtype=int):
        pp=pm.copy();pp[i*24-2:]=987654.;ff=frame.copy();ff.loc[i-1:,ENV]=987654.
        np.testing.assert_allclose(compact(pp,ff)[i],x[i],rtol=0,atol=0,equal_nan=True)
        checks.append(str(dates[i]))
    dump(OUT/'causality_checks.json',dict(passed=True,dates=checks,all_unavailable_PM_and_env_hidden=True,target_mask_unused_in_compact=True))
    availability=[]
    for name,cut,start,stop in prior.daily.FOLDS:
        fd=OUT/f'fold_{name}';fd.mkdir()
        valid=np.isfinite(joint).all(1)&(dates<=cut)&(pd.to_datetime(cal.target_source_last)<=pd.Timestamp(cut)+pd.Timedelta(hours=23))
        ids=np.flatnonzero(valid);raw=joint[ids];state=future_state(raw)
        apframe=pd.DataFrame(state,columns=STATE);apframe.insert(0,'Date',dates[ids])
        with threadpool_limits(limits=2):selected,selection=ex.fit_feature_selection(apframe,AP_CONFIG);labels,counts,centers,info=ex.cluster_training(apframe,selected,AP_CONFIG)
        q=exact_quotas(counts,int(.3*len(ids)));minimum=raw.min(0);span=np.maximum(np.ptp(raw,axis=0),1e-8)
        scaled=(raw-minimum)/span;means=np.stack([scaled[labels==k].mean(0) for k in range(len(counts))])
        ni=NearestNeighbors(n_neighbors=2).fit(scaled[:,:18]);dx=ni.kneighbors()[0][:,0]
        nj=NearestNeighbors(n_neighbors=2).fit(scaled);dj=nj.kneighbors()[0][:,0]
        # kneighbors(X=None) excludes each query itself: first returned isleaveoneout.
        np.savez_compressed(fd/'training_bundle.npz',calendar_ids=ids,raw=raw,known=known[ids],labels=labels,minimum=minimum,span=span,class_means=means,quotas=q)
        centers.to_csv(fd/'AP_centers.csv',index=False);dump(fd/'AP.json',info);dump(fd/'selection.json',selection)
        meta=dict(fold=name,n_train=len(ids),last_label=str(dates[ids[-1]]),last_label_source=str(cal.target_source_last.iloc[ids[-1]]),strict_trigger=info['expansion_triggered'],B=info['B'],n_classes=len(counts),selected=selected,quota_total=int(q.sum()),input_NN_max=float(2*np.quantile(dx,.95)),joint_NN_max=float(2*np.quantile(dj,.95)))
        dump(fd/'metadata.json',meta);availability.append(meta)
        print('PREPARED',meta,flush=True)
    dump(OUT/'preparation_complete.json',dict(completed=True,AP_fits=3,GAN_fits=0,validation_scored=False,availability=availability))

class G(nn.Module):
    def __init__(self,nclass,means,minimum,span):
        super().__init__();self.embedding=nn.Embedding(nclass,8)
        self.net=nn.Sequential(nn.Linear(18,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,28))
        self.register_buffer('means',torch.tensor(means,dtype=torch.float32));self.register_buffer('minimum',torch.tensor(minimum,dtype=torch.float32));self.register_buffer('span',torch.tensor(span,dtype=torch.float32))
    def forward(self,known,labels,z):
        scaled=self.means[labels]+self.net(torch.cat([known,self.embedding(labels),z],1));raw=scaled*self.span+self.minimum
        positive=list(range(12))+[12,13,14]+list(range(18,25))
        cols=[]
        for j in range(28):
            a=raw[:,j]
            if j in positive:a=self.span[j]*F.softplus(a/self.span[j],beta=20)
            if j in [15,25]:a=a.clamp(0,100)
            cols.append(a)
        raw=torch.stack(cols,1);return (raw-self.minimum)/self.span,raw

class D(nn.Module):
    def __init__(self,nclass):
        super().__init__();self.embedding=nn.Embedding(nclass,8);self.net=nn.Sequential(nn.Linear(38,64),nn.LeakyReLU(.2),nn.Linear(64,64),nn.LeakyReLU(.2),nn.Linear(64,1))
    def forward(self,a,c,l):return self.net(torch.cat([a,c,self.embedding(l)],1)).ravel()

def bundle(fd):
    with np.load(fd/'training_bundle.npz',allow_pickle=False) as z:b={k:z[k] for k in z.files}
    meta=js(fd/'metadata.json');ap=APClassConsistency(meta['selected'],pd.read_csv(fd/'AP_centers.csv'),js(fd/'AP.json'),full_names=STATE)
    return b,meta,ap

def fit_gan(fd,seed,route):
    dest=fd/f'seed_{seed}'/route
    if (dest/'training_complete.json').exists():return
    dest.mkdir(parents=True,exist_ok=False);b,meta,ap=bundle(fd)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    g=G(len(b['quotas']),b['class_means'],b['minimum'],b['span']);d=D(len(b['quotas']))
    torch.save(dict(G=g.state_dict(),D=d.state_dict()),dest/'initial_state.pt')
    og=torch.optim.Adam(g.parameters(),lr=CFG['learning_rate'],betas=(.5,.9));od=torch.optim.Adam(d.parameters(),lr=CFG['learning_rate'],betas=(.5,.9))
    raw=torch.tensor(b['raw'],dtype=torch.float32);real=(raw-g.minimum)/g.span;c=torch.tensor(b['known'],dtype=torch.float32);lab=torch.tensor(b['labels'],dtype=torch.long)
    rs=future_state(raw);std=rs.std(0,unbiased=False).clamp_min(1e-5);peak=rs[:,0].max();scale=std[0]
    rng=np.random.default_rng(seed+20261026);n=len(raw);history=[];plan_hash=hashlib.sha256()
    for epoch in range(100):
        order=rng.permutation(n);plan_hash.update(order.tobytes());logs=[]
        for start in range(0,n,CFG['batch_size']):
            ix=order[start:start+CFG['batch_size']];rr,cc,ll=real[ix],c[ix],lab[ix]
            if len(ix)<2:continue
            noises=rng.normal(size=(4,len(ix),8)).astype(np.float32);alpha=rng.random((3,len(ix),1),dtype=np.float32)
            plan_hash.update(noises.tobytes());plan_hash.update(alpha.tobytes())
            if epoch>=20:
                for k in range(3):
                    od.zero_grad();fake,_=g(cc,ll,torch.tensor(noises[k]));f=fake.detach();a=torch.tensor(alpha[k]);inter=(a*rr+(1-a)*f).requires_grad_(True)
                    grad=torch.autograd.grad(d(inter,cc,ll).sum(),inter,create_graph=True)[0];lp=F.relu(grad.norm(2,dim=1)-1).square().mean()
                    dl=d(f,cc,ll).mean()-d(rr,cc,ll).mean()+10*lp;dl.backward();torch.nn.utils.clip_grad_norm_(d.parameters(),10);od.step()
            og.zero_grad();fake,fr=g(cc,ll,torch.tensor(noises[3]));fs=future_state(fr)
            if epoch<20:loss=(fake-g.means[ll]).square().mean();covdi=covri=loss.detach()*0
            else:
                moments=(fake.mean(0)-rr.mean(0)).square().mean()+(fake.std(0,unbiased=False)-rr.std(0,unbiased=False)).square().mean()
                cov=lambda a,b:((a-a.mean())*(b-b.mean())).mean()
                covdi=cov(fs[:,0],fs[:,8])/(std[0]*std[8]);covri=cov(fs[:,0],fs[:,9])/(std[0]*std[9])
                phys=F.relu(covdi-.01)+F.relu(-covri-.01)
                peakloss=F.relu((fs[:,0]-peak)/scale).square().mean()
                loss=-d(fake,cc,ll).mean()+5*moments+.2*ap(fs,ll)+.2*peakloss+(.2*phys if route=='phys' else 0)
            loss.backward();torch.nn.utils.clip_grad_norm_(g.parameters(),10);og.step()
            logs.append([float(loss.detach()),float(covdi.detach()),float(covri.detach())])
        history.append(dict(epoch=epoch+1,loss=float(np.mean(logs,0)[0]),cov_DI=float(np.mean(logs,0)[1]),cov_RI=float(np.mean(logs,0)[2])))
        if epoch in [19,59,99]:print('GAN',fd.name,seed,route,epoch+1,flush=True)
    torch.save(dict(generator=g.state_dict(),critic=d.state_dict(),seed=seed,route=route,config=CFG),dest/'model.pt');pd.DataFrame(history).to_csv(dest/'training_history.csv',index=False)
    dump(dest/'training_complete.json',dict(completed=True,epochs=100,n=n,seed=seed,route=route,random_plan_sha256=plan_hash.hexdigest(),checkpoint='last_epoch_only',model_sha256=sha(dest/'model.pt')))

def generate(fd,seed,route):
    dest=fd/f'seed_{seed}'/route
    if (dest/'qualification.json').exists():return js(dest/'qualification.json')
    b,meta,ap=bundle(fd);g=G(len(b['quotas']),b['class_means'],b['minimum'],b['span']);g.load_state_dict(torch.load(dest/'model.pt',weights_only=False)['generator']);g.eval()
    rng=np.random.default_rng(seed+632026);requested=np.repeat(np.arange(len(b['quotas'])),b['quotas']);rows=[];parents=[];classes=[];allraw=[];allpass=[];allids=[];allnoise=[];selected_flat=[]
    scaled=(b['raw']-b['minimum'])/b['span'];nx=NearestNeighbors(n_neighbors=1).fit(scaled[:,:18]);nj=NearestNeighbors(n_neighbors=1).fit(scaled)
    for slot,label in enumerate(requested):
        ids=rng.choice(np.flatnonzero(b['labels']==label),64,replace=True);noise=rng.normal(size=(64,8)).astype(np.float32)
        with torch.no_grad():_,raw=g(torch.tensor(b['known'][ids],dtype=torch.float32),torch.full((64,),int(label)),torch.tensor(noise));assigned=ap.similarity(future_state(raw)).argmax(1).numpy()
        a=raw.numpy().astype(float);ss=(a-b['minimum'])/b['span'];dx=nx.kneighbors(ss[:,:18])[0][:,0];dj=nj.kneighbors(ss)[0][:,0]
        good=np.isfinite(a).all(1)&((ss>=-1e-6)&(ss<=1+1e-6)).all(1)&(assigned==label)&(dx>1e-6)&(dx<=meta['input_NN_max'])&(dj<=meta['joint_NN_max'])
        allraw.append(a);allpass.append(good);allids.append(ids);allnoise.append(noise)
        if good.any():
            k=int(np.flatnonzero(good)[0]);rows.append(a[k]);classes.append(label)
            # Same AP class and same conditioning day-of-year source for paired duplicate.
            parents.append(ids[k]);selected_flat.append(slot*64+k)
    accepted=np.asarray(rows).reshape(-1,28);lab=np.asarray(classes,int);parents=np.asarray(parents,int)
    rawstate=future_state(b['raw']);synth=future_state(accepted);nclass=len(b['quotas']);counts=np.bincount(lab,minlength=nclass);realcounts=np.bincount(b['labels'],minlength=nclass)
    qa=dict(quota_complete=bool(np.array_equal(counts,b['quotas'])),accepted=len(accepted),requested=len(requested),qualified=False,input_NN_min=None,joint_NN_max=None)
    if len(accepted) and np.all(counts>0):
        w=realcounts[lab]/counts[lab];w=w/w.sum();std=np.maximum(rawstate.std(0),1e-5);mu=w@synth
        meanerr=float(np.max(abs(mu-rawstate.mean(0))/std));cov=lambda j:float(w@((synth[:,0]-mu[0])*(synth[:,j]-mu[j]))/(std[0]*std[j]))
        vr=sum(realcounts[k]/len(rawstate)*np.var(rawstate[b['labels']==k,0]) for k in range(nclass));vg=sum(realcounts[k]/len(rawstate)*np.var(synth[lab==k,0]) for k in range(nclass));ratio=float(np.sqrt(vg/max(vr,1e-8)))
        ss=(accepted-b['minimum'])/b['span'];dx=nx.kneighbors(ss[:,:18])[0][:,0];dj=nj.kneighbors(ss)[0][:,0]
        histmean=float(np.max(abs(w@accepted[:,:18]-b['raw'][:,:18].mean(0))/np.maximum(b['raw'][:,:18].std(0),1e-5)))
        qa.update(mean_max_standardized_error=meanerr,input_mean_max_standardized_error=histmean,withinclass_PM_std_ratio=ratio,natural_cov_DI=cov(8),natural_cov_RI=cov(9),input_NN_min=float(dx.min()),joint_NN_max=float(dj.max()))
        qa['qualified']=bool(qa['quota_complete'] and meanerr<=.5 and histmean<=.5 and .5<=ratio<=2 and cov(8)<=.01 and cov(9)>=-.01)
    qa.update(strict_trigger=meta['strict_trigger'],strict_admitted_rows=len(accepted) if qa['qualified'] and meta['strict_trigger'] else 0,mechanism_admitted_rows=len(accepted) if qa['qualified'] else 0,fold=meta['fold'],seed=seed,route=route)
    np.savez_compressed(dest/'generation.npz',accepted_joint=accepted,requested_class=lab,matched_real_positions=parents,known=b['known'][parents],candidate_joint=np.concatenate(allraw),candidate_pass=np.concatenate(allpass),candidate_condition_positions=np.stack(allids),candidate_noise=np.stack(allnoise),selected_flat_indices=np.asarray(selected_flat,int),quota_requested_classes=requested)
    dump(dest/'qualification.json',qa);print('QUALIFIED',qa,flush=True);return qa

def fit_forecast():
    dates,pm,frame,cal,hours,x,known,joint=load();xx=np.c_[x,known];y=cal.copy();target=prior.rec.load()[2].PM25_archived_mean.to_numpy(float)
    predictions=[];ledger=[];fits=0;columns=js(OUT/'feature_names.json')
    for name,cut,start,stop in prior.daily.FOLDS:
        fd=OUT/f'fold_{name}';b,meta,ap=bundle(fd);ids=b['calendar_ids'];truth=b['raw'][:,18:22].mean(1);ev=np.flatnonzero((dates>=start)&(dates<=stop));ready=np.isfinite(x[ev,:12]).any(1);valid=ev[ready]
        real=HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=42)
        with threadpool_limits(limits=2):real.fit(xx[ids],truth)
        realpath=fd/'real_compact.joblib';joblib.dump(real,realpath);fits+=1
        for seed in SEEDS:
            for arm in ARMS:
                route='phys' if arm.endswith('phys') else 'no_cov';reason='shared deterministic realonly';m=real;added=0;path=realpath;training_path=fd/'training_bundle.npz'
                if arm!='real_compact':
                    dest=fd/f'seed_{seed}'/route;qa=js(dest/'qualification.json')
                    if qa['qualified']:
                        with np.load(dest/'generation.npz') as z:a=z['accepted_joint'];cc=z['known'];parents=z['matched_real_positions']
                        synthx=np.c_[a[:,:18],cc] if arm.startswith('GAN') else xx[ids[parents]]
                        synthy=a[:,18:22].mean(1) if arm.startswith('GAN') else truth[parents]
                        trainx=np.r_[xx[ids],synthx];trainy=np.r_[truth,synthy];weights=np.r_[np.ones(len(ids)),np.full(len(a),.3*len(ids)/len(a))]
                        m=HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=seed)
                        with threadpool_limits(limits=2):m.fit(trainx,trainy,sample_weight=weights)
                        added=len(a);fits+=1;reason='qualified mechanism ablation; strict trigger '+str(meta['strict_trigger'])
                        path=fd/f'seed_{seed}'/f'{arm}.joblib';joblib.dump(m,path);training_path=path.with_suffix('.training.npz');np.savez_compressed(training_path,x=trainx,y=trainy,weights=weights,real_calendar_ids=ids)
                    else:reason='wholebank rejected; zero synthetic rows; frozen realonly fallback'
                with threadpool_limits(limits=2):pr=np.maximum(m.predict(xx[valid]),0)
                pp=np.full(len(ev),np.nan);pp[ready]=pr
                for j,p in zip(ev,pp):predictions.append(dict(fold=name,seed=seed,arm=arm,date=str(dates[j]),reference_pm25=float(target[j]),predicted_pm25=float(p),evaluable=bool(cal.paired_evaluable.iloc[j] and np.isfinite(x[j,:12]).any()),complete24=bool(cal.paired_evaluable.iloc[j] and cal.complete24_target.iloc[j] and np.isfinite(x[j,:12]).any()),common834=bool(cal.paired_evaluable.iloc[j] and cal.old834_evaluable.iloc[j] and np.isfinite(x[j,:12]).any()),input_available=bool(np.isfinite(x[j,:12]).any()),strict_trigger=meta['strict_trigger'],added_rows=added,strict_policy_added_rows=0 if not meta['strict_trigger'] else added,policy_kind='forced_mechanism_ablation' if not meta['strict_trigger'] else 'strict_triggered',reason=reason))
                ledger.append(dict(fold=name,seed=seed,arm=arm,n_train=len(ids),added_rows=added,reason=reason,model_path=str(path),model_sha256=sha(path),columns=columns,training_artifact=str(training_path),training_artifact_sha256=sha(training_path),training_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),strict_trigger=meta['strict_trigger']))
        pd.DataFrame(predictions).to_csv(OUT/'predictions_partial.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions_full_calendar.csv',index=False);dump(OUT/'fit_ledger.json',ledger)
    dump(OUT/'completion.json',dict(completed=True,GAN_fits=18,HGB_fits=fits,outer_test_accessed=False,numeric_cap=prior.daily.CAP,independent_audit_pending=True))

def train():
    assert js(OUT/'preparation_complete.json')['completed']
    if (OUT/'completion.json').exists():raise FileExistsError('Already completed')
    assert all(sha(p)==h for p,h in js(OUT/'protected_sources.json').items())
    banks=[]
    for fold in prior.daily.FOLDS:
        fd=OUT/f'fold_{fold[0]}'
        for seed in SEEDS:
            for route in ['no_cov','phys']:fit_gan(fd,seed,route);banks.append(generate(fd,seed,route))
            a=fd/f'seed_{seed}'/'no_cov';b=fd/f'seed_{seed}'/'phys'
            aa=torch.load(a/'initial_state.pt',weights_only=False);bb=torch.load(b/'initial_state.pt',weights_only=False)
            assert all(torch.equal(aa[k][v],bb[k][v]) for k in aa for v in aa[k]);assert js(a/'training_complete.json')['random_plan_sha256']==js(b/'training_complete.json')['random_plan_sha256']
    dump(OUT/'all_qualifications.json',banks);dump(OUT/'generation_frozen_before_scoring.json',dict(completed=True,GAN_fits=18))
    fit_forecast()

if __name__=='__main__':
    if sys.argv[1:] == ['prepare']:prepare()
    elif sys.argv[1:] == ['train']:train()
    else:raise SystemExit('Use prepare or train')
