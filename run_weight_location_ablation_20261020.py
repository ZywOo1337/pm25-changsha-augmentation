"""Post-result diagnostic: quality-weighted expert, unweighted calibration.
No new tree/GAN fit; explicit exploratory extension, old trial untouched.
"""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import oof_spatial_meta_models_20261019 as math
from pm25_evaluation import scores

ROOT=Path(__file__).resolve().parent;OLD=ROOT/'outputs/input_quality_trial_20261020';OUT=ROOT/'outputs/weight_location_ablation_20261020'
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o):Path(p).write_text(json.dumps(math.jsonable(o),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    assert js(OLD/'audit_receipt.json')['verified'];OUT.mkdir(exist_ok=False)
    dump(OUT/'protocol_before_head_fits.json',dict(purpose='Isolate location of coverage weighting, after inspecting prior trial results',
        exploratory_after_results=True,primary_original_Q_P_unchanged=True,numeric_cap='2021-02-21',
        intervention='Reuse Q trained trees and same H,q/statistics, set only meta-training weights to 1',
        arms=['U_C','U_A','U_P'],fixed_ridge=.01,fixed_softsign_eta=.2,tree_fits=0,GAN_fits=0,
        guard='Every seed: all/ordinary RMSE<=old_C, high RMSE<old_C, missed/false events<=old_C, absolute timing sum<=old_C',
        original_labels_unchanged=True,new_test_data=False))
    df=pd.read_csv(OLD/'all_daily_predictions.csv',float_precision='round_trip');df['fold']=df.fold.astype(str)
    frames=[];audit=[];hashes={str(OLD/'all_daily_predictions.csv'):sha(OLD/'all_daily_predictions.csv')}
    for seed in [42,2026,3407]:
        for fold in ['2018','2019','2020']:
            for kind in ['C','A','P']:
                source=OLD/f'heads/seed_{seed}/fold_{fold}/Q_{kind}';folder=OUT/f'heads/seed_{seed}/fold_{fold}/U_{kind}';folder.mkdir(parents=True)
                for name in ['model.npz','fit_arrays.npz','evaluation_NO_LABELS.npz']:hashes[str(source/name)]=sha(source/name)
                f=bank(source/'fit_arrays.npz');original=bank(source/'model.npz');ev=bank(source/'evaluation_NO_LABELS.npz')
                assert max(f['dates'])<min(ev['dates']) and max(ev['dates'])<='2021-02-21'
                solved=math.solve(f['H'],f['q'],kind);model=dict(original);model['theta']=solved['theta'];np.savez_compressed(folder/'model.npz',**model)
                prediction=math.predict(ev['pD'],ev['pR'],ev['base'],ev['chemistry'],model)
                # Independent affine replay and original-objective KKT calculation.
                theta=model['theta'];H=f['H'];q=f['q'];g=2*H.T@(H@theta-q)/len(q);obj=np.mean((H@theta-q)**2)
                if kind!='C':
                    eta=.2 if kind=='P' else 0;active=np.array([theta[3]<0,theta[4]>0,theta[5]<0]);g[3:]+=.02*theta[3:]+2*eta*theta[3:]*active
                    obj+=.01*np.sum(theta[3:]**2)+eta*np.sum(theta[3:][active]**2)
                projected=np.maximum(theta[:2]-g[:2],0)
                if projected.sum()>1:
                    u=theta[:2]-g[:2];first=np.clip((u[0]-u[1]+1)/2,0,1);projected=np.array([first,1-first])
                kkt=max(abs(theta[:2]-projected).max(),abs(g[2:]).max() if len(theta)>2 else 0)
                assert kkt<=solved['KKT_limit'];np.testing.assert_allclose(obj,solved['objective'],atol=1e-12)
                he=np.column_stack([(ev['pD']-ev['base'])/float(model['s']),(ev['pR']-ev['base'])/float(model['s'])])
                if kind!='C':he=np.column_stack([he,np.ones(len(he)),(ev['chemistry']-model['mean'])/model['scale']])
                replay=np.maximum(ev['base']+float(model['s'])*(he@theta),0);np.testing.assert_allclose(replay,prediction,atol=1e-10)
                part=df[df.seed.eq(seed)&df.fold.eq(fold)&df.arm.eq('old_C')].copy();assert part.date.tolist()==ev['dates'].tolist()
                part['predicted_pm25']=prediction;part['arm']='U_'+kind;frames.append(part)
                audit.append(dict(seed=seed,fold=fold,arm='U_'+kind,KKT=kkt,train_rows=len(q),train_max_date=max(f['dates']),maximum_replay_error=float(abs(replay-prediction).max())))
    new=pd.concat(frames,ignore_index=True);new.to_csv(OUT/'new_daily_predictions.csv',index=False)
    combined=pd.concat([df,new],ignore_index=True);combined.to_csv(OUT/'all_daily_predictions.csv',index=False)
    metrics=[];events=[];pooled=[]
    for (seed,arm,fold),p in combined.groupby(['seed','arm','fold']):
        p=p.sort_values('date');m,e=scores(p.date,p.observed_pm25,p.predicted_pm25,reference_kind='provided_final_table_unknown',day_window='unknown')
        key=dict(seed=int(seed),arm=arm,fold=fold);metrics.append(dict(**key,**m));events.extend(dict(**key,**r) for r in e)
    for (seed,arm),p in combined.groupby(['seed','arm']):
        y=p.observed_pm25.to_numpy();error=p.predicted_pm25.to_numpy()-y;rows=[m for m in metrics if m['seed']==seed and m['arm']==arm]
        result=dict(seed=int(seed),arm=arm,rmse_all=float(np.sqrt(np.mean(error**2))),rmse_high=float(np.sqrt(np.mean(error[y>75]**2))),rmse_clean=float(np.sqrt(np.mean(error[y<=75]**2))))
        for k in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum']:result[k]=sum(m[k] for m in rows)
        pooled.append(result)
    pd.DataFrame(metrics).to_csv(OUT/'fold_metrics.csv',index=False);pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False)
    pool=pd.DataFrame(pooled);pool.to_csv(OUT/'pooled_metrics.csv',index=False)
    means=pool.groupby('arm').mean(numeric_only=True).drop(columns='seed');means.to_csv(OUT/'three_seed_means.csv')
    gates=[]
    for arm in ['U_C','U_A','U_P']:
        for seed in [42,2026,3407]:
            p=pool[pool.seed.eq(seed)&pool.arm.eq(arm)].iloc[0];b=pool[pool.seed.eq(seed)&pool.arm.eq('old_C')].iloc[0]
            c={k:bool(p[k]<=b[k]+1e-10) for k in ['rmse_all','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum']};c['rmse_high']=bool(p.rmse_high<b.rmse_high-1e-10)
            gates.append(dict(seed=seed,arm=arm,checks=c,passed=all(c.values())))
    dump(OUT/'screening_decision.json',dict(exploratory_after_results=True,gates=gates,eligible=[a for a in ['U_C','U_A','U_P'] if all(g['passed'] for g in gates if g['arm']==a)]))
    assert all(sha(p)==h for p,h in hashes.items());dump(OUT/'source_hashes.json',hashes)
    dump(OUT/'audit_receipt.json',dict(verified=True,heads_replayed=len(audit),tree_fits=0,GAN_fits=0,maximum_KKT=max(r['KKT'] for r in audit),
        scope='Independent objective and algebra inside extension script; original expert audit inherited',sources_unchanged=True,checks=audit))
    print(means.loc[['old_C','B_C','Q_C','U_C','Q_A','U_A','Q_P','U_P']].to_string())

if __name__=='__main__':main()
