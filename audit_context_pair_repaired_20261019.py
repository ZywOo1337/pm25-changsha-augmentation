"""Independent zero-fit chronology, representation, KKT and delivery replay.

The new runner, model module and optimizers are never imported.  Historical
tree forward replay is certified by the protected, verified previous audit;
this audit independently reconstructs every new linear forward and score.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse, ast, hashlib, json
import numpy as np
import pandas as pd
import audit_shared_spatial_20261019 as shared
import audit_local_residual_factorial_20261019 as previous

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/context_pair_correction_20261019_repaired'
OLD=ROOT/'outputs/oof_spatial_correction_20261019'
REVIEW=ROOT/'diagnostics/context_pair_repaired_review_20261019'
PREFIX=ROOT/'data/multicity_training_prefix_20261018'
SEEDS=[42,2026,3407]
FOLDS=shared.FOLDS
NEW=['S_scale','I_context','K_pair_context','KP_pair_context_soft']
DIMS=dict(zip(NEW,[7,10,13,13])); PRIMARY=NEW[-1]
CACHED=['L56_local','R59_shared_residual','C_oof_simplex','A_oof_additive','P_oof_softphysics']
ARMS=CACHED+NEW
CHEMS=['NO2','DI','RI']
NAMES=['alphaD','alphaR','gamma0','background','chem_NO2','chem_DI','chem_RI',
       'context_NO2','context_DI','context_RI','pair_NO2','pair_DI','pair_RI']
CONTROL_FILES=['fold_metrics.csv','event_metrics.csv','all_daily_predictions.csv','pooled_metrics.csv','three_seed_means.csv',
 'B0_fold_metrics.csv','B0_all54events.csv','B0_all1089days.csv','B0_pooled_one_predictor.csv','meta_coefficients.csv',
 'meta_output_contributions.csv','screening_decision.json']
EXPECTED_SOURCE={'run_context_pair_correction_20261019_repaired.py':'6fed0438f4198d403244a2694bff186703cb4c3f437bf394171ae275bbdc0b02',
 'context_pair_meta_models_20261019.py':'0738ad79c61ae07e0f718e7b388568627740a79fdd3242d6921f54b69f4323aa'}
SOURCES={}
ORIGINAL=ROOT/'outputs/context_pair_correction_20261019'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(p,x):
    assert not p.exists(),p
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def equal(a,b,atol=1e-9):np.testing.assert_allclose(a,b,atol=atol,rtol=1e-12)
def exact(a,b):
    a,b=np.asarray(a),np.asarray(b)
    assert a.dtype.str==b.dtype.str and a.shape==b.shape and a.tobytes()==b.tobytes()
def norm(f):
    if 'fold' in f:f['fold']=f.fold.astype(str)
    return f
def hashes():
    counts={}
    for name in ['source_hashes.json','legacy_protection_hashes.json']:
        entries=read(OUT/name);counts[name]=len(entries)
        for p,h in entries.items():assert sha(track(p))==h,p
    for name,h in EXPECTED_SOURCE.items():assert sha(track(ROOT/name))==h
    for p in (OUT/'code_snapshot').glob('*.py'):assert sha(track(p))==sha(track(ROOT/p.name))
    return counts
def pair(x):
    # Written independently as two-point covariance; runner uses difference product.
    pm=x[:,0,54:56];chem=np.stack([x[:,1,[1,18,19]],x[:,2,[1,18,19]]],axis=1)
    mean=pm.mean(1)
    kap=(pm[:,:,None]*chem).mean(1)-mean[:,None]*chem.mean(1)
    # The covariance identity can cancel large DI magnitudes. The exact saved
    # arithmetic below is independently checked against this identity.
    exact_k=(pm[:,0]-pm[:,1])[:,None]*(chem[:,0]-chem[:,1])/4.
    np.testing.assert_allclose(kap,exact_k,atol=2e-9,rtol=2e-11)
    swapped=(pm[:,1]-pm[:,0])[:,None]*(chem[:,1]-chem[:,0])/4.
    np.testing.assert_array_equal(swapped,exact_k)
    return dict(peer_PM=pm.copy(),peer_chemistry=chem,kappa=exact_k,b0=np.maximum(mean,0.))
def old_h(a,fit):
    return np.column_stack([(a['pD']-a['base'])/float(fit['s']),(a['pR']-a['base'])/float(fit['s']),
        np.ones(len(a['base'])),(a['chemistry']-fit['old_mean'])/fit['old_scale']])
def new_h(h,base,kappa,stats,arm):
    bz=(base-float(stats['b_mean']))/float(stats['b_scale'])
    out=np.column_stack([h[:,:3],bz,h[:,3:6]])
    if DIMS[arm]>=10:out=np.column_stack([out,bz[:,None]*h[:,3:6]])
    if DIMS[arm]==13:out=np.column_stack([out,(kappa-stats['kappa_mean'])/stats['kappa_scale']])
    assert out.shape==(len(base),DIMS[arm]);return out
def features():
    manifest=read(PREFIX/'source_manifest.json');assert manifest['numeric_cap']=='2021-02-21'
    entries={r['city']:r for r in manifest['workbooks']};frames=[]
    for city in shared.CITIES:
        p=PREFIX/f'{city}.csv';assert sha(track(p))==entries[city]['prefix_sha256'];frames.append(csv(p))
    original=shared.build(frames);X=np.zeros((2178,3,65));X[:,:,:59]=original['X']
    for city,peers in enumerate(shared.NEIGHBOURS):
        mean=np.stack([original['X'][:,peer][:,[1,18,19]] for peer in peers],1).mean(1)
        X[:,city,59:62]=mean;X[:,city,62:65]=original['X'][:,city][:,[1,18,19]]-mean
    a=bank(OLD/'training_features.npz');assert a['X'].shape==X.shape
    np.testing.assert_array_equal(a['X'],X)
    for k in ['y','base','dates','city']:np.testing.assert_array_equal(a[k],original[k])
    expected=pair(X);saved=bank(OUT/'pair_feature_bank.npz');assert set(saved)==set(expected)|{'dates'}
    np.testing.assert_array_equal(saved['dates'],a['dates'])
    for k,v in expected.items():np.testing.assert_array_equal(saved[k],v)
    # Changing current target PM at every day cannot enter same-day kappa/base.
    altered=[f.copy() for f in frames];altered[0]['PM25']+=123.456
    changed=shared.build(altered);modified=X.copy();modified[:,:,:59]=changed['X']
    rebuilt=pair(modified)
    for k in expected:np.testing.assert_array_equal(rebuilt[k],expected[k])
    assert not np.array_equal(changed['y'][:,0],a['y'][:,0])
    return a,expected
def repair_check():
    history=read(REVIEW/'packaging_repair_history.json')
    assert history['occurred'] and history['completed_optimizer_calls_before_interruption']==3
    assert history['models_saved']==history['metric_evaluations']==0 and not history['result_based_selection']
    assert history['repaired_completed_problems_planned']==36 and history['total_optimizer_calls_if_completed']==39
    assert history['scientific_inputs_objective_prior_solver_and_gates_unchanged']
    for p,h in history['original_artifact_hashes'].items():assert sha(track(p))==h,p
    assert not list(ORIGINAL.rglob('model.npz')) and not list(ORIGINAL.rglob('fit_receipt.json'))
    assert not (ORIGINAL/'run_complete.json').exists()
    assert len(list(ORIGINAL.glob('worker_seed_*/started.json')))==3
    # Normalize only the six explicitly documented packaging/provenance edits.
    # All model computation, chronology, acceptance and metric ASTs must agree.
    class PackagingNormalizer(ast.NodeTransformer):
        def visit_Constant(self,node):
            if node.value=='outputs/context_pair_correction_20261019_repaired':node.value='outputs/context_pair_correction_20261019'
            elif node.value=='run_context_pair_correction_20261019_repaired.py':node.value='run_context_pair_correction_20261019.py'
            return node
        def visit_Call(self,node):
            self.generic_visit(node)
            node.keywords=[k for k in node.keywords if k.arg not in ['execution_repair','prior_interrupted_optimizer_calls','total_optimizer_calls_including_interrupted']]
            return node
        def visit_List(self,node):
            self.generic_visit(node)
            node.elts=[n for n in node.elts if not (isinstance(n,ast.Constant) and n.value=='diagnostics/context_pair_repaired_review_20261019/packaging_repair_history.json')]
            return node
        def visit_Assign(self,node):
            self.generic_visit(node)
            if any(isinstance(t,ast.Name) and t.id=='receipt' for t in node.targets) and isinstance(node.value,ast.Call):
                node.value.keywords=[k for k in node.value.keywords if k.arg!='actual_optimization_problems']
            return node
    oldsrc=track(ROOT/'run_context_pair_correction_20261019.py').read_text(encoding='utf-8')
    newsrc=track(ROOT/'run_context_pair_correction_20261019_repaired.py').read_text(encoding='utf-8')
    assert ast.dump(PackagingNormalizer().visit(ast.parse(oldsrc)))==ast.dump(PackagingNormalizer().visit(ast.parse(newsrc)))
    old_protocol=read(ORIGINAL/'protocol_before_training.json')['protocol'];p=read(OUT/'protocol_before_training.json')['protocol'].copy()
    assert p.pop('prior_interrupted_optimizer_calls')==3 and p.pop('total_optimizer_calls_including_interrupted')==39
    assert 'duplicate keyword' in p.pop('execution_repair')
    assert p==old_protocol
    for relative in ['pair_feature_bank.npz']+[f'inputs/seed_{s}/fold_{f}/{n}' for s in SEEDS for f,_,_ in FOLDS for n in ['fit_arrays.npz','evaluation_inputs_NO_LABELS.npz']]:
        old,new=bank(ORIGINAL/relative),bank(OUT/relative);assert set(old)==set(new)
        for k in old:exact(old[k],new[k])
    for s in SEEDS:
        for f,_,_ in FOLDS:assert sha(track(ORIGINAL/f'inputs/seed_{s}/fold_{f}/own_meta_statistics.json'))==sha(track(OUT/f'inputs/seed_{s}/fold_{f}/own_meta_statistics.json'))
    for name in CONTROL_FILES:assert sha(track(ORIGINAL/'controls'/name))==sha(track(OUT/'controls'/name))
    return dict(original_interrupted_calls=3,new_completed_problems_planned=36,total_calls_including_interrupted=39,
      source_AST_identical_after_packaging_only_normalization=True,original_outputs_protected=True,
      all_repaired_input_arrays_byte_identical_to_original_prepared=True,model_objective_solver_and_gates_unchanged=True)
def input_check():
    assert read(OUT/'prepared.json')['completed']
    assert read(ROOT/'diagnostics/oof_spatial_review_20261019/audit_receipt.json')['verified']
    assert read(ROOT/'diagnostics/context_pair_review_20261019/synthetic_mathcheck.json')['verified']
    counts=hashes();a,pairs=features();protocol=read(OUT/'protocol_before_training.json')['protocol']
    assert protocol['new_tree_fits']==protocol['new_GAN_fits']==protocol['expert_refits']==0
    assert protocol['new_optimization_problems']==36 and protocol['arms']==ARMS and protocol['primary']==PRIMARY
    assert protocol['solver']['ftol']==1e-14 and protocol['solver']['maxiter']==2000 and protocol['solver']['restarts']==0
    assert 'C_gate' in protocol and 'B0_gate' in protocol and 'Cfive' in protocol['repair_gate']
    for name in CONTROL_FILES:assert sha(track(OUT/'controls'/name))==sha(track(OLD/name))
    fits={};evals={};legal=[]
    for seed in SEEDS:
        for (fold,start,end),expected_n in zip(FOLDS,[358,723,1089]):
            src=OLD/f'meta_inputs/seed_{seed}/fold_{fold}';folder=OUT/f'inputs/seed_{seed}/fold_{fold}'
            old=bank(src/'fit_arrays.npz');oe=bank(src/'evaluation_inputs_NO_LABELS.npz')
            f=bank(folder/'fit_arrays.npz');e=bank(folder/'evaluation_inputs_NO_LABELS.npz')
            assert set(e)==set(oe)|{'old_H','kappa'}|{'H_'+arm for arm in NEW}
            assert not {'y','q','absolute_y','reference_pm25','observed_pm25'}.intersection(e)
            for k in oe:exact(e[k],oe[k])
            for k in ['q','absolute_y','base','pD','pR','chemistry','dates','origins','expert_train_end','s']:exact(f[k],old[k])
            for dst,sk in [('old_H','H'),('old_mean','mean'),('old_scale','scale')]:exact(f[dst],old[sk])
            assert len(f['q'])==expected_n and f['dates'][0]=='2017-03-01'
            assert f['dates'][-1]==str(np.datetime64(start)-np.timedelta64(8,'D'))
            assert ((f['dates'].astype('datetime64[D]')-f['expert_train_end'].astype('datetime64[D]'))>=np.timedelta64(8,'D')).all()
            ids=np.searchsorted(a['dates'],f['dates']);eid=np.searchsorted(a['dates'],e['dates'])
            np.testing.assert_array_equal(a['dates'][ids],f['dates']);np.testing.assert_array_equal(a['dates'][eid],e['dates'])
            assert e['dates'][0]==start and e['dates'][-1]==end and e['dates'][-1]<='2021-02-21'
            np.testing.assert_array_equal(f['absolute_y'],a['y'][ids,0]);exact(f['kappa'],pairs['kappa'][ids]);exact(e['kappa'],pairs['kappa'][eid])
            np.testing.assert_array_equal(f['base'],pairs['b0'][ids]);np.testing.assert_array_equal(e['base'],pairs['b0'][eid])
            np.testing.assert_array_equal(f['chemistry'],a['X'][ids,0,62:65]);np.testing.assert_array_equal(e['chemistry'],a['X'][eid,0,62:65])
            equal(f['q'],(a['y'][ids,0]-f['base'])/float(f['s']),0)
            stats={'b_mean':np.asarray(f['base'].mean()),'b_scale':np.asarray(f['base'].std(ddof=0)),
                   'kappa_mean':pairs['kappa'][ids].mean(0),'kappa_scale':pairs['kappa'][ids].std(0,ddof=0)}
            for k,v in stats.items():exact(f[k],v)
            assert float(f['b_scale'])>0 and (f['kappa_scale']>0).all()
            oh=old_h(f,f);oeh=old_h(e,f);equal(oh,f['old_H'],0);equal(oeh,e['old_H'],0)
            for arm in NEW:
                exact(f['H_'+arm],new_h(oh,f['base'],f['kappa'],stats,arm))
                exact(e['H_'+arm],new_h(oeh,e['base'],e['kappa'],stats,arm))
            stats_json=read(folder/'own_meta_statistics.json');assert stats_json['n']==expected_n
            for k in stats:equal(stats_json[k],stats[k],0)
            fits[(seed,fold)]=f;evals[(seed,fold)]=e
            legal.append(dict(seed=seed,fold=fold,n=expected_n,first=str(f['dates'][0]),last=str(f['dates'][-1]),evaluation_n=len(eid)))
    for fold,_,_ in FOLDS:
        for seed in SEEDS[1:]:
            for k in ['old_mean','old_scale','s','b_mean','b_scale','kappa_mean','kappa_scale','dates','q','absolute_y','base','kappa']:
                exact(fits[(seed,fold)][k],fits[(42,fold)][k])
    repair_check()
    return a,pairs,fits,evals,legal,counts
def precheck():
    a,pairs,fits,evals,legal,counts=input_check()
    assert not list(OUT.glob('worker_seed_*/started.json')),'Precheck must precede real-data fitting'
    for p,h in SOURCES.items():assert sha(p)==h,p
    dump(REVIEW/'precheck_source_hashes.json',SOURCES)
    r=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),audit_real_data_fits=0,audit_optimizer_steps=0,
      new_runner_imported=False,new_model_imported=False,raw_city_prefix_rebuilt=True,feature65_exact=True,pair_bank_exact=True,
      kappa_covariance_identity_checked=True,neighbour_exchange_invariant=True,target_current_PM_perturbation_has_no_pair_effect=True,
      all_old_H_q_s_statistics_reused_byte_exact=True,new_statistics_only_legal_past_OOF=True,evaluation_labels_excluded=True,
      copied_C_B0_controls_byte_identical=True,legal_meta_rows=legal,numeric_cap='2021-02-21',old_internal_validation_read=False,
      outer_evaluation=False,protected_counts=counts,source_hashes=EXPECTED_SOURCE,auditor_sha256=sha(__file__),packaging_repair=repair_check())
    dump(REVIEW/'precheck_receipt.json',r);print(json.dumps(r,ensure_ascii=False,indent=2))

def triangle_projection(v):
    # Independent enumeration of triangle's vertices and orthogonal edge feet.
    candidates=[np.array([0.,0.]),np.array([1.,0.]),np.array([0.,1.]),
                np.array([np.clip(v[0],0,1),0.]),np.array([0.,np.clip(v[1],0,1)])]
    t=np.clip((1+v[0]-v[1])/2,0,1);candidates.append(np.array([t,1-t]))
    if v.min()>=0 and v.sum()<=1:candidates.append(v.copy())
    return min(candidates,key=lambda c:np.dot(c-v,c-v))
def objective(theta,H,q,arm):
    err=H@theta-q;mse=float(np.dot(err,err)/len(q));g=2*(H*err[:,None]).mean(0)
    ridge=.01*float(theta[3:]@theta[3:]);g[3:]+=.02*theta[3:]
    slopes=np.broadcast_to(theta[4:7],(len(H),3)).copy()
    if len(theta)>=10:slopes+=H[:,3,None]*theta[7:10]
    signs=np.array([1.,-1.,1.]);excess=np.maximum(-slopes*signs,0.);sign=0.
    if arm==PRIMARY:
        sign=.2*float(np.sum(excess**2)/len(q))
        g[4:7]-=.4*signs*excess.mean(0)
        g[7:10]-=.4*signs*(H[:,3,None]*excess).mean(0)
    pg=theta[:2]-triangle_projection(theta[:2]-g[:2])
    return dict(objective=mse+ridge+sign,mse=mse,ridge_term=ridge,sign_penalty=sign,gradient=g,
                gradient_Linf=float(abs(g).max()),alpha_projected_gradient=pg,
                KKT_Linf=max(float(abs(pg).max()),float(abs(g[2:]).max())),slopes=slopes,
                conditional_violation_counts=(excess>0).sum(0),conditional_violation_fraction=(excess>0).mean(0))
def terms_and_raw(H,e,f,theta):
    t=np.pad(theta,(0,13-len(theta)));s=float(f['s']);bz=H[:,3];z=H[:,4:7]
    kz=(e['kappa']-f['kappa_mean'])/f['kappa_scale']
    terms={'expert_correction':s*(H[:,0]*t[0]+H[:,1]*t[1]),'additive_intercept':np.full(len(H),s*t[2]),'background_main':s*bz*t[3]}
    for j,name in enumerate(CHEMS):
        terms['chemical_main_'+name]=s*z[:,j]*t[4+j]
        terms['context_'+name]=s*bz*z[:,j]*t[7+j]
        terms['pair_'+name]=s*kz[:,j]*t[10+j]
    raw=e['base']+float(f['s'])*(H@theta)
    equal(raw,e['base']+sum(terms.values()))
    return terms,raw,kz
def compare_row(actual,expected,skip=()):
    for key,val in expected.items():
        if key not in skip:shared.field_error(actual[key],val)
def compare_cached(actual,expected):
    actual=actual.loc[:,expected.columns].reset_index(drop=True);expected=expected.reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_exact=True)
def final_audit():
    assert read(REVIEW/'precheck_receipt.json')['verified']
    a,pairs,fits,evals,legal,counts=input_check();done=read(OUT/'run_complete.json')
    assert done['completed'] and done['actual_optimization_problems']==36
    assert done['prior_interrupted_optimizer_calls']==3 and done['total_optimizer_calls_including_interrupted']==39
    assert done['new_tree_fits']==done['new_GAN_fits']==done['expert_refits']==0
    assert not list(OUT.glob('worker_seed_*/numerical_failure.json'))
    metrics=norm(csv(OUT/'fold_metrics.csv'));events=norm(csv(OUT/'event_metrics.csv'));daily=norm(csv(OUT/'all_daily_predictions.csv'))
    pools=csv(OUT/'pooled_metrics.csv');inventory=norm(csv(OUT/'fit_inventory.csv'))
    assert len(metrics)==81 and len(events)==1458 and len(daily)==29403 and len(pools)==27 and len(inventory)==81
    assert set(daily.arm)==set(ARMS) and daily.date.max()=='2021-02-21'
    assert not daily.duplicated(['seed','fold','arm','date']).any()
    for name,combined in [('fold_metrics.csv',metrics),('event_metrics.csv',events),('all_daily_predictions.csv',daily),('pooled_metrics.csv',pools)]:
        old=norm(csv(OUT/'controls'/name));compare_cached(combined[combined.arm.isin(CACHED)],old)
    assert inventory[inventory.arm.isin(CACHED)].cached_control.all()
    assert not inventory[inventory.arm.isin(NEW)].cached_control.any()
    assert inventory[inventory.arm.isin(NEW)].actual_optimization_problems.eq(1).all()
    assert inventory[inventory.arm.isin(CACHED)].actual_optimization_problems.eq(0).all()
    coefs=norm(csv(OUT/'context_pair_meta_coefficients.csv'));assert len(coefs)==36
    contribution=norm(csv(OUT/'context_pair_output_contributions.csv'));assert len(contribution)==13068
    frame_map={};fit_values={};checks=[];kkt_max=forward_max=gradient_max=0.;clipped_rows=0
    for seed in SEEDS:
        wd=OUT/f'worker_seed_{seed}';wc=read(wd/'complete.json');ws=read(wd/'started.json');wi=norm(csv(wd/'fit_inventory.csv'))
        assert wc['completed'] and wc['actual_optimization_problems']==12 and wc['restarts']==wc['new_tree_fits']==0
        assert ws['problems_planned']==12 and len(wi)==12 and wi.accepted.all() and wi.actual_optimization_problems.eq(1).all()
        for fold,_,_ in FOLDS:
            f=fits[(seed,fold)];e=evals[(seed,fold)]
            for arm in NEW:
                folder=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}';m=bank(folder/'model.npz');r=read(folder/'fit_receipt.json')
                theta=m['theta'];H=f['H_'+arm];He=e['H_'+arm]
                assert set(m)=={'arm','theta','s','old_mean','old_scale','b_mean','b_scale','kappa_mean','kappa_scale'}
                assert str(m['arm'])==arm and theta.shape==(DIMS[arm],) and np.isfinite(theta).all()
                for key in ['s','old_mean','old_scale','b_mean','b_scale','kappa_mean','kappa_scale']:exact(m[key],f[key])
                assert r['seed']==seed and str(r['fold'])==fold and r['arm']==arm and r['n']==len(f['q'])
                assert r['accepted'] and r['optimizer_success'] and r['feasible'] and r['finite'] and r['optimizer_status']==0
                assert r['actual_optimization_problems']==1 and r['restarts']==0 and not r['evaluation_labels_read']
                assert r['first_meta_date']==str(f['dates'][0]) and r['last_meta_date']==str(f['dates'][-1])
                np.testing.assert_array_equal(r['initial_theta'],np.zeros(DIMS[arm]))
                assert r['fixed_settings']=={'method':'SLSQP','maxiter':2000,'ftol':1e-14}
                assert 0<r['iterations']<=2000 and r['function_evaluations']>=1 and r['jacobian_evaluations']>=1
                assert len(r['history'])==r['iterations'] and [v['iteration'] for v in r['history']]==list(range(1,r['iterations']+1))
                assert all(np.isfinite(v['objective']) and np.isfinite(v['KKT_Linf']) for v in r['history'])
                value=objective(theta,H,f['q'],arm);fit_values[(seed,fold,arm)]=value
                feasibility=min(theta[0],theta[1],1-theta[:2].sum())
                limit=1e-7*(1+float(abs(H.T@f['q']/len(H)).max())+float(abs(theta).max()))
                equal(r['constraint_minimum'],feasibility,1e-14);equal(r['KKT_limit'],limit,1e-15)
                assert feasibility>=-1e-9 and value['KKT_Linf']<=limit
                for key in ['objective','mse','ridge_term','sign_penalty','gradient_Linf','KKT_Linf']:
                    equal(r[key],value[key],1e-11)
                for key in ['gradient','alpha_projected_gradient','conditional_violation_counts','conditional_violation_fraction']:equal(r[key],value[key],1e-11)
                gradient_max=max(gradient_max,float(abs(np.asarray(r['gradient'])-value['gradient']).max()));kkt_max=max(kkt_max,value['KKT_Linf'])
                # Nonnegative final floor is only an inference rule; optimize raw.
                raw_train=f['base']+float(f['s'])*(H@theta);y=f['absolute_y']
                assert (y>=0).all();assert np.all((np.maximum(raw_train,0)-y)**2<=(raw_train-y)**2+1e-9)
                expected_terms,raw,kz=terms_and_raw(He,e,f,theta)
                p=csv(folder/'predictions_NO_LABELS.csv');assert not {'observed_pm25','y','q','absolute_y'}.intersection(p)
                assert p.date.tolist()==e['dates'].tolist()
                for key in ['observed_lag1','pD','pR']:equal(p[key],e[key])
                equal(p.b0,e['base']);equal(p.b_z,He[:,3]);equal(p.unclipped_prediction,raw);equal(p.predicted_pm25,np.maximum(raw,0))
                forward_max=max(forward_max,float(abs(p.predicted_pm25-np.maximum(raw,0)).max()));clipped_rows+=int((raw<0).sum())
                for key,val in expected_terms.items():equal(p[key],val)
                slopes=objective(theta,He,np.zeros(len(He)),arm)['slopes']
                for j,name in enumerate(CHEMS):
                    equal(p['kappa_'+name],e['kappa'][:,j]);equal(p['kappa_z_'+name],kz[:,j]);equal(p['z_'+name],He[:,4+j])
                    equal(p['conditional_slope_'+name],slopes[:,j]);equal(p['explicit_raw_derivative_'+name],float(f['s'])/f['old_scale'][j]*slopes[:,j])
                frame=daily[daily.seed.eq(seed)&daily.fold.eq(fold)&daily.arm.eq(arm)]
                compare_cached(frame,p);ids=np.searchsorted(a['dates'],e['dates'])
                equal(frame.observed_pm25,a['y'][ids,0]);equal(frame.observed_lag1,a['X'][ids,0,20]);equal(frame.spatial_base,e['base'])
                copy=contribution[contribution.seed.eq(seed)&contribution.fold.eq(fold)&contribution.arm.eq(arm)];compare_cached(frame,copy)
                frame_map[(seed,fold,arm)]=frame
                coefficient=coefs[coefs.seed.eq(seed)&coefs.fold.eq(fold)&coefs.arm.eq(arm)];assert len(coefficient)==1;c=coefficient.iloc[0]
                equal(c[NAMES].to_numpy(float),np.pad(theta,(0,13-len(theta))))
                for key in ['s','b_mean','b_scale']:equal(c[key],f[key])
                for key in ['objective','mse','ridge_term','sign_penalty','KKT_Linf','KKT_limit']:equal(c[key],r[key],1e-11)
                assert c.meta_rows==len(f['q']) and c.first_meta_date==str(f['dates'][0]) and c.last_meta_date==str(f['dates'][-1])
                assert c.accepted and c.optimizer_success and c.iterations==r['iterations']
                for j,name in enumerate(CHEMS):
                    for key in ['old_mean','old_scale','kappa_mean','kappa_scale']:equal(c[key+'_'+name],f[key][j])
                    equal(c['training_violation_count_'+name],value['conditional_violation_counts'][j]);equal(c['training_violation_fraction_'+name],value['conditional_violation_fraction'][j])
                wrow=wi[wi.fold.eq(fold)&wi.arm.eq(arm)];assert len(wrow)==1
                for key in ['accepted','optimizer_success','iterations','KKT_Linf','KKT_limit']:shared.field_error(wrow.iloc[0][key],r[key])
                checks.append(dict(seed=seed,fold=fold,arm=arm,accepted=True,KKT_Linf=value['KKT_Linf'],KKT_limit=limit,
                    train_objective=value['objective'],train_raw_normalized_MSE=value['mse'],final_floor_rows=int((raw<0).sum())))
            # Each feasible nested model's saved solution supplies an upper
            # bound; no refit or optimizer is called by this audit.
            oldC=bank(OLD/f'meta_models/seed_{seed}/fold_{fold}/C_oof_simplex/model.npz')['theta']
            c_mse=float(np.mean((f['old_H'][:,:2]@oldC-f['q'])**2))
            for arm in NEW:assert fit_values[(seed,fold,arm)]['objective']<=c_mse+2e-6
            for smaller,larger in [('S_scale','I_context'),('I_context','K_pair_context')]:
                assert fit_values[(seed,fold,larger)]['objective']<=fit_values[(seed,fold,smaller)]['objective']+2e-6
            tk=bank(OUT/f'fits/seed_{seed}/fold_{fold}/K_pair_context/model.npz')['theta']
            assert fit_values[(seed,fold,PRIMARY)]['objective']<=objective(tk,f['H_'+PRIMARY],f['q'],PRIMARY)['objective']+2e-6
    assert len(checks)==36
    # Independently re-score all nine arms, including unchanged controls.
    all_m=[];all_e=[];poolmap={}
    for seed in SEEDS:
        for fold,start,end in FOLDS:
            ids=np.flatnonzero((a['dates']>=start)&(a['dates']<=end));dates=a['dates'][ids];y=a['y'][ids,0];lag=a['X'][ids,0,20]
            for arm in ARMS:
                f=daily[daily.seed.eq(seed)&daily.fold.eq(fold)&daily.arm.eq(arm)];assert f.date.tolist()==dates.tolist()
                equal(f.observed_pm25,y);equal(f.observed_lag1,lag)
                mm,ee=shared.metric_oracle.scores(dates,y,lag,f.predicted_pm25.to_numpy())
                actual=metrics[metrics.seed.eq(seed)&metrics.fold.eq(fold)&metrics.arm.eq(arm)];assert len(actual)==1
                assert set(actual)-{'seed','fold','arm'}<=set(mm)
                compare_row(actual.iloc[0],{k:v for k,v in mm.items() if k in actual})
                erows=events[events.seed.eq(seed)&events.fold.eq(fold)&events.arm.eq(arm)].sort_values('event_id');assert len(erows)==len(ee)
                assert erows.policy.eq('fixed_context_pair' if arm in NEW else 'fixed_OOF_CAP').all()
                for (_,row),item in zip(erows.iterrows(),ee):compare_row(row,item)
                all_m.append(dict(seed=seed,fold=fold,arm=arm,**mm));all_e.extend(dict(seed=seed,fold=fold,arm=arm,**row) for row in ee)
        for arm in ARMS:
            f=daily[daily.seed.eq(seed)&daily.arm.eq(arm)];ee=[r for r in all_e if r['seed']==seed and r['arm']==arm];mm=[r for r in all_m if r['seed']==seed and r['arm']==arm]
            result=previous.pool(f,ee,mm);poolmap[(seed,arm)]=result
            actual=pools[pools.seed.eq(seed)&pools.arm.eq(arm)];assert len(actual)==1
            assert set(actual)-{'seed','arm'}<=set(result);compare_row(actual.iloc[0],{k:v for k,v in result.items() if k in actual})
    assert len(all_m)==81 and len(all_e)==1458
    means=csv(OUT/'three_seed_means.csv').set_index('arm');assert len(means)==9
    for arm in ARMS:
        for col in means:
            shared.field_error(means.loc[arm,col],pools[pools.arm.eq(arm)][col].mean())
    # Rebuild the one deterministic spatial baseline, without seed replication.
    bm=norm(csv(OUT/'B0_fold_metrics.csv'));be=norm(csv(OUT/'B0_all54events.csv'));bd=norm(csv(OUT/'B0_all1089days.csv'));base_m=[];base_e=[]
    assert len(bm)==3 and len(be)==54 and len(bd)==1089 and 'seed' not in bd
    for name in ['B0_fold_metrics.csv','B0_all54events.csv','B0_all1089days.csv','B0_pooled_one_predictor.csv']:assert sha(track(OUT/name))==sha(track(OUT/'controls'/name))
    for fold,start,end in FOLDS:
        ids=np.flatnonzero((a['dates']>=start)&(a['dates']<=end));f=bd[bd.fold.eq(fold)]
        assert f.date.tolist()==a['dates'][ids].tolist();equal(f.predicted_pm25,pairs['b0'][ids]);equal(f.observed_pm25,a['y'][ids,0]);equal(f.observed_lag1,a['X'][ids,0,20])
        mm,ee=shared.metric_oracle.scores(a['dates'][ids],a['y'][ids,0],a['X'][ids,0,20],pairs['b0'][ids])
        actual=bm[bm.fold.eq(fold)].iloc[0];compare_row(actual,{k:v for k,v in mm.items() if k in actual.index})
        erows=be[be.fold.eq(fold)].sort_values('event_id');assert len(erows)==len(ee)
        for (_,row),item in zip(erows.iterrows(),ee):compare_row(row,item)
        base_m.append(mm);base_e.extend(ee)
    b0=previous.pool(bd,base_e,base_m);stored=csv(OUT/'B0_pooled_one_predictor.csv').iloc[0]
    compare_row(stored,{k:v for k,v in b0.items() if k in stored.index})
    diffs=norm(csv(OUT/'KP_K_daily_difference.csv')).sort_values(['seed','fold','date']).reset_index(drop=True);assert len(diffs)==3267
    coefdiff=norm(csv(OUT/'KP_K_coefficient_difference.csv'));assert len(coefdiff)==9
    for seed in SEEDS:
        for fold,_,_ in FOLDS:
            k=frame_map[(seed,fold,'K_pair_context')];kp=frame_map[(seed,fold,PRIMARY)]
            d=diffs[diffs.seed.eq(seed)&diffs.fold.eq(fold)];assert d.date.tolist()==k.date.tolist();equal(d.observed_pm25,k.observed_pm25)
            for col in d:
                if col.startswith('KP_minus_K_'):equal(d[col],kp[col[11:]].to_numpy()-k[col[11:]].to_numpy())
            terms=['expert_correction','additive_intercept','background_main']+[stem+name for stem in ['chemical_main_','context_','pair_'] for name in CHEMS]
            equal(d.KP_minus_K_unclipped_prediction,d[['KP_minus_K_'+term for term in terms]].sum(axis=1))
            ka=coefs[coefs.seed.eq(seed)&coefs.fold.eq(fold)&coefs.arm.eq('K_pair_context')].iloc[0];pa=coefs[coefs.seed.eq(seed)&coefs.fold.eq(fold)&coefs.arm.eq(PRIMARY)].iloc[0]
            dd=coefdiff[coefdiff.seed.eq(seed)&coefdiff.fold.eq(fold)].iloc[0]
            for col in NAMES+['objective','mse','ridge_term','sign_penalty']:
                equal(dd['K_'+col],ka[col]);equal(dd['KP_'+col],pa[col]);equal(dd['KP_minus_K_'+col],pa[col]-ka[col])
    comparisons=csv(OUT/'all_models_vs_B0_and_C.csv');assert len(comparisons)==27 and comparisons.B0_one_predictor_not_three_seeds.all()
    keys=['rmse_all','rmse_high','rmse_clean','bias_all','bias_high','bias_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']
    for row in comparisons.itertuples():
        for key in keys:
            model=poolmap[(row.seed,row.arm)][key];control=poolmap[(row.seed,'C_oof_simplex')][key]
            for stem,val in [('model_',model),('B0_',b0[key]),('model_minus_B0_',model-b0[key]),('C_',control),('model_minus_C_',model-control)]:
                shared.field_error(getattr(row,stem+key),val)
    gate=read(OUT/'screening_decision.json');rows=[];five=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']
    for seed in SEEDS:
        p=poolmap[(seed,PRIMARY)];d=poolmap[(seed,'L56_local')];c=poolmap[(seed,'C_oof_simplex')]
        req={k+'_not_more':bool(p[k]<=d[k]) for k in five+['matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        pf={r['fold']:r for r in all_m if r['seed']==seed and r['arm']==PRIMARY};df={r['fold']:r for r in all_m if r['seed']==seed and r['arm']=='L56_local'}
        req.update(weighted_timing_lower=bool(p['weighted_timing_cost']<d['weighted_timing_cost']),timing_lower_in_two_folds=sum(pf[f]['weighted_timing_cost']<df[f]['weighted_timing_cost'] for f,_,_ in FOLDS)>=2)
        br={k+'_not_more':bool(p[k]<=b0[k]) for k in five};cr={k+'_not_more':bool(p[k]<=c[k]) for k in five}
        aligned=all(r['highest_event_matched'] and r['highest_event_offset_days']==0 and r['maximum_prediction_date']==r['peak_date'] for r in pf.values())
        rows.append(dict(seed=seed,requirements=req,primary_passed=all(req.values()),B0_requirements=br,stable_beyond_B0=all(br.values()),C_requirements=cr,stable_beyond_C=all(cr.values()),all_three_highest_processes_aligned=bool(aligned)))
    assert gate['primary']==PRIMARY and gate['results']==rows
    bools={'primary_passed_all_three':all(r['primary_passed'] for r in rows),'stable_beyond_spatial_base_all_three':all(r['stable_beyond_B0'] for r in rows),
       'stable_beyond_C_all_three':all(r['stable_beyond_C'] for r in rows),'all_nine_peak_cases_aligned':all(r['all_three_highest_processes_aligned'] for r in rows),
       'training_screen_repaired':all(r['primary_passed'] and r['stable_beyond_B0'] and r['stable_beyond_C'] and r['all_three_highest_processes_aligned'] for r in rows)}
    for key,val in bools.items():assert gate[key]==done[key]==val
    assert not gate['adopted'] and not gate['final_problem_solved'] and not done['adopted'] and not done['final_problem_solved']
    assert not done['old_internal_validation_read'] and not done['outer_evaluation'] and gate['historical_fold_exploration']
    hashes()
    for p,h in SOURCES.items():assert sha(p)==h,p
    dump(REVIEW/'audit_source_hashes.json',SOURCES);pd.DataFrame(checks).to_csv(REVIEW/'model_KKT_forward_checks.csv',index=False)
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),audit_fits=0,audit_optimizer_steps=0,
      new_runner_imported=False,new_model_imported=False,new_solve_calls=0,new_tree_fits=0,new_GAN_fits=0,
      actual_optimization_problems_verified=36,cached_seed_arms=5,cached_old_model_replay='Protected prior independent audit; unchanged prior tables byte-identical. No new tree inference needed.',
      new_linear_models_independently_replayed=36,all_gradients_objectives_and_projected_KKT_verified=True,
      max_KKT_Linf=kkt_max,maximum_gradient_error=gradient_max,maximum_forward_error=forward_max,final_floor_rows=clipped_rows,
      raw_convex_training_objective_distinguished_from_final_floor=True,fold_metric_rows=81,event_rows=1458,daily_rows=29403,
      pooled_rows=27,three_seed_means_rows=9,new_coefficients_rows=36,new_contribution_rows=13068,KP_K_daily_rows=3267,
      deterministic_B0_predictors=1,deterministic_B0_days=1089,deterministic_B0_events=54,
      all_D_B0_C_and_peak_gates_independently_rebuilt=True,all_nested_training_objective_checks_passed=True,
      numeric_cap='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
      protected_counts=counts,source_files_checked=len(SOURCES),auditor_sha256=sha(__file__),packaging_repair=repair_check(),**bools)
    dump(REVIEW/'audit_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['precheck','audit']);args=parser.parse_args()
    {'precheck':precheck,'audit':final_audit}[args.action]()
