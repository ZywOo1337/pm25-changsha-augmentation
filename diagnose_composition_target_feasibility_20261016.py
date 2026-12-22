"""Zero-fit, training-only audit of composition-target numerical feasibility."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'outputs/density_rise_20261015'
OUT=ROOT/'diagnostics/composition_target_feasibility_20261016'
FOLDS={'main':'2022-02-28','historical_2020':'2020-02-29','historical_2021':'2021-02-28'}
SEEDS=(42,2026,3407)
ARMS=('real_only','bootstrap','parent_epoch100')
QUANTILES=(0.,.01,.05,.5,.95,.99,1.)
K_LEVELS=(1e-12,1e-6,.001,.01,.05,.5)
HASHES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path=Path(path).resolve();digest=sha(path)
    assert str(path) not in HASHES or HASHES[str(path)]==digest
    HASHES[str(path)]=digest
    return path


def js(path):return json.loads(track(path).read_text(encoding='utf-8'))


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def stats(x):
    x=np.asarray(x,float)
    assert np.isfinite(x).all()
    return {f'q{q:g}':float(v) for q,v in zip(QUANTILES,np.quantile(x,QUANTILES))}


def rho(error,q=.75):return np.maximum(q*error,(q-1.)*error)


def main():
    assert js(RUN/'experiment_complete.json')['completed']
    assert not OUT.exists(),'Refusing overwrite'
    OUT.mkdir(parents=True)
    track(__file__)
    write(OUT/'protocol_before_inspection.json',dict(new_fits=0,new_GAN_calls=0,new_draws=0,
        sources='21 actual training bundles only, original fitted source and exact saved NPZ',
        no_validation_or_later_numeric_inputs=True,threadpool_limit=1,
        nuisance='Same-source in-sample base, phase score, mixing fraction and nonrise; never called OOF or calibrated',
        a='(1-m)*base + m*(lag-(1-p)*down)',k='m*p',z='(y-a)/k for k>0; no flooring or clipping',
        q=.75,MSE_weight='changed_full_weights*k**2',pinball_weight='changed_full_weights*k',
        prospective_fit_subset='Original full_delta>0 only; all other groups descriptive',
        diagnostic_quantiles=QUANTILES,diagnostic_k_levels=K_LEVELS,
        numerical_probes='u=0,source_up,50,250; direct concentration loss vs weighted pseudo-target loss, plus k=0 constant',
        no_new_threshold_selection=True,no_performance_guarantee=True))
    groups,bundles=[],[]
    max_reconstruction=0.;max_loss_relative=0.
    for fold,end in FOLDS.items():
        for arm in ARMS:
            for seed in ((42,) if arm=='real_only' else SEEDS):
                source=RUN/f'fold_{fold}/seed_{seed}/{arm}'
                audit=js(source/'fitted_rises/training_audit.json')
                assert audit['train_end']==end and audit['fit_seed']==seed
                with np.load(track(source/'fitted_rises/density_y_delta_q75_fit_arrays.npz'),allow_pickle=False) as f:
                    x=f['full_x38'].copy();y=f['full_y'].copy();delta=f['full_delta'].copy()
                    rise=f['rise_mask'].copy();w=f['changed_full_weights'].copy();ids=f['context_id'].copy()
                assert rise.dtype==np.bool_ and np.array_equal(rise,delta>0)
                model=joblib.load(track(source/'density_y_delta_q75/predictor.joblib'))['model']
                details=model.predict_details(x)
                b,m,p,d,u=(details[k] for k in ('base_prediction','mixing_fraction','rise_probability',
                                                'nonrise_magnitude','rise_magnitude'))
                lag=x[:,model.base_names.index('PM25_lag1')]
                np.testing.assert_array_equal(y-lag,delta)
                assert np.isfinite(np.c_[b,m,p,d,u]).all()
                assert (p>=0).all() and (p<=1).all() and (m>=0).all() and (m<=1).all()
                assert (d>=0).all() and (d<=lag).all() and (u>=0).all()
                a=(1.-m)*b+m*(lag-(1.-p)*d)
                k=m*p
                active=k>0
                z=np.full(len(k),np.nan);z[active]=(y[active]-a[active])/k[active]
                assert np.isfinite(z[active]).all()
                reconstructed=a+k*u
                difference=float(np.max(np.abs(reconstructed-details['predicted_pm25'])))
                max_reconstruction=max(max_reconstruction,difference)
                np.testing.assert_allclose(reconstructed,details['predicted_pm25'],rtol=0,atol=1e-12)
                assert (lag+p*u-(1.-p)*d>=-1e-12).all()
                for probe in (np.zeros(len(k)),u,np.full(len(k),50.),np.full(len(k),250.)):
                    direct_error=y-(a+k*probe)
                    for power in (1,2):
                        direct=float(np.sum(w*(rho(direct_error) if power==1 else direct_error**2)))
                        err=z[active]-probe[active]
                        pseudo=float(np.sum(w[active]*k[active]**power*(rho(err) if power==1 else err**2)))
                        constant=float(np.sum(w[~active]*(rho(y[~active]-a[~active]) if power==1 else (y[~active]-a[~active])**2)))
                        relative=abs(direct-pseudo-constant)/max(1.,abs(direct))
                        max_loss_relative=max(max_loss_relative,relative)
                        assert relative<1e-12
                nr=int(audit['n_real']);real=np.arange(len(y))<nr
                gg={'real_all':real,'real_rise':real&rise,'real_high_rise':real&rise&(y>75),
                    'real_extreme_delta_gt100':real&(delta>100),'real_nonrise':real&~rise,
                    'generated_all':~real,'generated_rise':~real&rise,
                    'generated_high_rise':~real&rise&(y>75),'generated_nonrise':~real&~rise}
                for group,mask in gg.items():
                    row=dict(fold=fold,arm=arm,seed=seed,group=group,n=int(mask.sum()))
                    if mask.any():
                        for name,value in {'p':p,'m':m,'k':k,'base_error':b-y,'delta':delta}.items():
                            row.update({name+'_'+nameq:v for nameq,v in stats(value[mask]).items()})
                        for level in K_LEVELS:row[f'n_k_lt_{level:g}']=int(np.sum(mask&(k<level)))
                        az=mask&active
                        row['n_k_zero']=int(np.sum(mask&~active))
                        row['phase_accuracy']=float(np.mean((p[mask]>=.5)==rise[mask]))
                        row['phase_Brier']=float(np.mean((p[mask]-rise[mask])**2))
                        row['base_RMSE']=float(np.sqrt(np.mean((b[mask]-y[mask])**2)))
                        row['n_z_finite']=int(az.sum())
                        if az.any():
                            row.update({'z_'+nameq:v for nameq,v in stats(z[az]).items()})
                            row.update({'z_minus_delta_'+nameq:v for nameq,v in stats(z[az]-delta[az]).items()})
                            row['n_z_lt0']=int(np.sum(z[az]<0))
                            for level in (1e3,1e6,1e12):row[f'n_abs_z_gt_{level:g}']=int(np.sum(abs(z[az])>level))
                            row['pinball_weight_mass_ratio']=float(np.sum(w[az]*k[az])/np.sum(w[mask]))
                            row['MSE_weight_mass_ratio']=float(np.sum(w[az]*k[az]**2)/np.sum(w[mask]))
                    groups.append(row)
                folder=OUT/f'fold_{fold}/seed_{seed}/{arm}';folder.mkdir(parents=True)
                np.savez_compressed(folder/'in_sample_composition_arrays.npz',y=y,lag=lag,delta=delta,
                    p=p,m=m,base=b,down=d,a=a,k=k,z=z,weights=w,rise_mask=rise,
                    real_mask=real,context_id=ids)
                bundles.append(dict(fold=fold,arm=arm,seed=seed,n=len(y),n_real=nr,
                    n_generated=len(y)-nr,n_rise=int(rise.sum()),n_rise_k_zero=int(np.sum(rise&~active)),
                    rise_k_min=float(k[rise].min()),rise_z_min=float(z[rise&active].min()),
                    rise_z_max=float(z[rise&active].max()),
                    n_rise_z_negative=int(np.sum(rise&active&(z<0))),
                    reconstruction_max_abs_difference=difference))
    assert len(bundles)==21
    pd.DataFrame(groups).to_csv(OUT/'all_training_group_distributions.csv',index=False)
    pd.DataFrame(bundles).to_csv(OUT/'all21_training_bundle_summaries.csv',index=False)
    assert all(sha(path)==digest for path,digest in HASHES.items())
    write(OUT/'integrity_audit.json',dict(verified=True,new_fits=0,new_GAN_calls=0,new_draws=0,
        actual_training_bundles=21,no_validation_numeric_inputs=True,
        nuisance_is_in_sample=True,OOF=False,no_naturally_calibrated_probability_claim=True,
        down_bounded_by_observed_lag_all_rows=True,tail_nonnegative_all_rows=True,
        max_prediction_reconstruction_difference=max_reconstruction,
        max_loss_identity_relative_difference=max_loss_relative,
        source_unchanged=True,source_sha256=HASHES))
    table=pd.DataFrame(groups)
    print(pd.DataFrame(bundles).to_string(index=False))
    print(table[table.arm.eq('parent_epoch100')&table.group.eq('real_high_rise')][['fold','seed','n','p_q0','p_q0.5','k_q0','k_q0.5','z_q0','z_q0.5','z_q1','n_z_lt0','base_RMSE']].to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
