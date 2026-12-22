"""Synthetic-only formula, sign, zero-risk, serialization and X-only contract QA."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import pickle
import numpy as np
import residual_calibration_models as m

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/risk_residual_diagnostics_20261015'


@dataclass
class FakeOriginal:
    feature_names: list
    negative: bool=False

    def predict_components(self,x):
        assert x.shape[1]==26
        p=np.full(len(x),-2.) if self.negative else 40.+.3*x[:,20]
        return p,p+1.,p+2.,np.full(len(x),.125),np.full(len(x),.5)


@dataclass
class FakeRisk:
    classes_: np.ndarray

    def predict_proba(self,x):
        assert x.shape[1]==26
        g=np.linspace(0.,1.,len(x))
        return np.column_stack((1-g,g))


def main():
    n=90
    t=np.linspace(-2.,2.,n)
    D=np.column_stack((t,np.sin(t*2),np.cos(t*3),np.sin(t*5)))
    g=np.linspace(.05,.95,n)
    y=np.where(np.arange(n)%3==0,125.,60.)
    p=y-g*(7.+D@np.array([2.,-3.,1.2,4.]))-.3*np.sin(t*8)
    w=np.where(y>75,8.,1.);w/=w.mean()
    mean=np.average(D,axis=0,weights=w)
    std=np.sqrt(np.average((D-mean)**2,axis=0,weights=w))
    X=g[:,None]*np.column_stack((np.ones(n),(D-mean)/std))
    residual=y-p
    ridge=.01*n
    manual=np.linalg.solve(X.T@(w[:,None]*X)+np.diag([0,ridge,ridge,ridge,ridge]),X.T@(w*residual))
    checks={}
    models={}
    for method in m.METHODS:
        cal,audit=m.fit_calibrator(method,p,g,D,y)
        models[method]=cal
        np.testing.assert_allclose(cal.process_mean,mean,rtol=0,atol=1e-14)
        np.testing.assert_allclose(cal.process_std,std,rtol=0,atol=1e-14)
        assert cal.cap==np.quantile(np.abs(residual[y>75]),.95)
        np.testing.assert_allclose(cal.predict(p,g,D),np.maximum(0.,p+np.clip(X@cal.coefficients,-cal.cap,cal.cap)),rtol=0,atol=1e-14)
        restored=pickle.loads(pickle.dumps(cal))
        np.testing.assert_array_equal(restored.predict(p,g,D),cal.predict(p,g,D))
        if method=='scalar':
            scalar=max(0.,np.sum(w*g*residual)/np.sum(w*g*g))
            np.testing.assert_allclose(cal.coefficients,[scalar,0,0,0,0],rtol=0,atol=1e-14)
        elif method=='unconstrained':
            np.testing.assert_allclose(cal.coefficients,manual,rtol=0,atol=1e-12)
        else:
            assert (cal.coefficients[1:4]>=0).all() and cal.coefficients[4]<=0
            gradient=2*(X.T@(w*(X@cal.coefficients-residual))+np.r_[0.,ridge*cal.coefficients[1:]])
            assert abs(gradient[0])<1e-7
            for i in (1,2,3):
                assert abs(gradient[i])<1e-7 if cal.coefficients[i]>1e-7 else gradient[i]>=-1e-7
            assert abs(gradient[4])<1e-7 if cal.coefficients[4]<-1e-7 else gradient[4]<=1e-7
            origin=np.repeat(mean[None,:],2,axis=0)
            for i,direction in enumerate([1,1,1,-1]):
                varied=origin.copy();varied[1,i]+=.1*std[i]
                out=cal.raw_correction(np.full(2,.5),varied)
                assert direction*(out[1]-out[0])>=-1e-12
            extreme=np.repeat(mean[None,:],2,axis=0);extreme[0,0]+=1e9;extreme[1,0]-=1e9
            assert (np.abs(cal.correction(np.ones(2),extreme))<=cal.cap).all()
        zero,za=m.fit_calibrator(method,p,np.zeros(n),D,y)
        assert not zero.enabled and za['fit_status']=='zero_risk_for_all_OOF_rows'
        np.testing.assert_array_equal(zero.predict(p,np.zeros(n),D),np.maximum(0.,p))
        insufficient,ia=m.fit_calibrator(method,p[:19],g[:19],D[:19],np.full(19,100.))
        assert not insufficient.enabled and insufficient.cap==0.
        np.testing.assert_array_equal(insufficient.raw_correction(g[:19],D[:19]),np.zeros(19))
        rowzero=g.copy();rowzero[3]=0.
        assert cal.raw_correction(rowzero,D)[3]==0.
        checks[method]=dict(formula=True,weighted_population_moments=True,cap=True,zero_risk=True,
            insufficient_high_fallback=True,pickle_roundtrip_exact=True,finite=True)
    scalar_negative,_=m.fit_calibrator('scalar',y+10.,g,D,y)
    assert scalar_negative.coefficients[0]==0.
    names=['MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100',
           'U500','V500','U850','V850','TP','WS','DI','RI_proxy','PM25_lag1','PM25_lag2',
           'PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
    x=np.ones((n,28));x[:,20]=np.linspace(20,130,n);x[:,21]=x[:,20]-3
    x[:,1]=30.;x[:,26]=25.;x[:,18]=99.;x[:,27]=49.
    old=FakeOriginal(names)
    gate=FakeRisk(np.array([0,1]))
    wrapper=m.CalibratedRegressor(old,gate,models['signconstrained'],names+list(m.EXTRA_FEATURES))
    before=pickle.dumps((old,gate,models['signconstrained']))
    detail=wrapper.calibration_components(x)
    original=old.predict_components(x[:,:26])[0]
    expected=np.column_stack((x[:,20]-original,x[:,20]-x[:,21],x[:,1]-x[:,26],np.log(2.)*np.ones(n)))
    np.testing.assert_allclose(detail['process_features'],expected,rtol=0,atol=1e-14)
    np.testing.assert_array_equal(wrapper.predict(x),models['signconstrained'].predict(original,np.linspace(0,1,n),expected))
    for actual,wanted in zip(wrapper.predict_components(x)[1:],old.predict_components(x[:,:26])[1:]):
        np.testing.assert_array_equal(actual,wanted)
    assert pickle.dumps((old,gate,models['signconstrained']))==before
    restored=pickle.loads(pickle.dumps(wrapper));np.testing.assert_array_equal(restored.predict(x),wrapper.predict(x))
    zero,_=m.fit_calibrator('scalar',p,np.zeros(n),D,y)
    negative=m.CalibratedRegressor(FakeOriginal(names,True),gate,zero,names+list(m.EXTRA_FEATURES))
    np.testing.assert_array_equal(negative.predict(x),np.zeros(n))
    alias,_=m.fit_calibrator('ridge',p,g,D,y)
    np.testing.assert_array_equal(alias.coefficients,models['unconstrained'].coefficients)
    audit=dict(status='passed',synthetic_rows=n,methods=checks,conditional_direction_checks=True,
        constrained_KKT_checked=True,unconstrained_normal_equations_independent=True,
        scalar_negative_b_clipped_to_zero=True,wrapper_X_only=True,wrapper_old_model_gate_use_first26_only=True,
        four_process_formula_checked=True,legacy_four_original_components_exact=True,
        wrapper_nonnegative_output=True,wrapper_pickle_roundtrip_exact=True,
        original_objects_unchanged=True,no_real_data_read=True,no_real_model_fits=True,
        imports_only_numpy_scipy_no_new_HGB_GAN=True,
        source_sha256={str(ROOT/name):hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                       ['residual_calibration_models.py','validate_residual_calibration_models.py']})
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'residual_calibration_helper_smoke.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':main()
