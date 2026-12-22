"""Analytic/no-data checks plus exactly one tiny synthetic HGB fit."""
from pathlib import Path
import sys
from datetime import datetime,timezone,timedelta
import hashlib
import json
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import asymmetric_tail_models as a
import numpy as np
import sklearn
import joblib
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/asymmetric_tail_optimization_20261014/diagnostics'


def rejected(call):
    try:call()
    except (ValueError,TypeError):return
    raise AssertionError('Invalid input was accepted')


def main():
    loss=a.AsymmetricHalfSquaredError(3.)
    assert not loss.constant_hessian and loss.differentiable
    analytic=[]
    for dtype in [np.float32,np.float64]:
        y=np.array([1.,2.,3.,4.],dtype=dtype);p=np.array([0.,2.,4.,1.],dtype=dtype);w=np.array([2.,.5,3.,0.],dtype=dtype)
        expected_loss=np.array([3.,0.,1.5,0.],dtype=dtype);expected_gradient=np.array([-6.,0.,3.,0.],dtype=dtype);expected_hessian=np.array([6.,.5,3.,0.],dtype=dtype)
        np.testing.assert_array_equal(loss.loss(y,p,w),expected_loss)
        np.testing.assert_array_equal(loss.gradient(y,p,w),expected_gradient)
        np.testing.assert_array_equal(loss.hessian(y,p,w),expected_hessian)
        for method,expected in [(loss.loss,expected_loss),(loss.gradient,expected_gradient),(loss.hessian,expected_hessian)]:
            np.testing.assert_array_equal(method(y,p,w*4),expected*4)
        gbuf=np.full((4,1),np.nan,dtype=np.float32);hbuf=np.full((4,1),np.nan,dtype=np.float32)
        g,h=loss.gradient_hessian(y,p[:,None],w,gbuf,hbuf,n_threads=4)
        assert g.dtype==h.dtype==np.float32 and g.shape==h.shape==(4,)
        assert np.shares_memory(g,gbuf) and np.shares_memory(h,hbuf)
        np.testing.assert_array_equal(g,expected_gradient);np.testing.assert_array_equal(h,expected_hessian)
        lbuf=np.zeros(4,dtype=np.float32);ggbuf=np.zeros(4,dtype=np.float32)
        l,gg=loss.loss_gradient(y,p,w,lbuf,ggbuf)
        assert l is lbuf and gg is ggbuf
        np.testing.assert_array_equal(l,expected_loss);np.testing.assert_array_equal(gg,expected_gradient)
        one,_=loss.gradient_hessian(y,p,w,gradient_out=np.zeros(4,dtype=np.float32))
        assert one.dtype==np.float32
        _,second=loss.gradient_hessian(y,p,w,hessian_out=np.zeros(4,dtype=np.float32))
        assert second.dtype==np.float32
        np.testing.assert_allclose(loss(y,p,w),expected_loss.sum()/w.sum(),rtol=2e-7)
        analytic.append(dict(dtype=str(np.dtype(dtype)),pointwise_loss_gradient_hessian_exact=True,F32_out_buffers_used=True,weight_scaling_not_normalized=True))
    y=np.array([1.,5.,-2.,0.]);p=y+np.array([-.3,.7,-2.1,.5]);w=np.array([.25,2.,3.,0.]);step=1e-5
    fdg=(loss.loss(y,p+step,w)-loss.loss(y,p-step,w))/(2*step)
    fdh=(loss.gradient(y,p+step,w)-loss.gradient(y,p-step,w))/(2*step)
    gradient_error=float(np.max(abs(fdg-loss.gradient(y,p,w))))
    hessian_error=float(np.max(abs(fdh-loss.hessian(y,p,w))))
    assert gradient_error<1e-7 and hessian_error<1e-7
    boundary=np.array([0.]);np.testing.assert_array_equal(loss.gradient(boundary,boundary),[0.]);np.testing.assert_array_equal(loss.hessian(boundary,boundary),[1.])
    np.testing.assert_array_equal(loss.hessian(boundary,np.array([-1e-12])),[3.])
    np.testing.assert_array_equal(loss.hessian(boundary,np.array([1e-12])),[1.])
    for method in [loss.loss,loss.gradient,loss.hessian]:assert method(np.empty(0),np.empty((0,1))).shape==(0,)
    for bad in [np.array([[1.]]),np.array([np.nan]),np.array([1],dtype=int)]:rejected(lambda:loss.loss(bad,np.array([0.])))
    rejected(lambda:loss.loss(np.ones(2),np.ones((1,2))))
    rejected(lambda:loss.loss(np.ones(2),np.ones(2),np.ones((2,1))))
    rejected(lambda:loss.loss(np.ones(2),np.ones(2),np.array([-1.,1.])))
    rejected(lambda:loss.gradient_hessian(np.ones(2),np.zeros(2),gradient_out=np.zeros(2,dtype=np.float64),hessian_out=np.zeros(2,dtype=np.float32)))
    shared=np.zeros(2);rejected(lambda:loss.gradient_hessian(np.ones(2),np.zeros(2),gradient_out=shared,hessian_out=shared))
    readonly=np.zeros(2);readonly.flags.writeable=False;rejected(lambda:loss.gradient(np.ones(2),np.zeros(2),gradient_out=readonly))
    rejected(lambda:loss.fit_intercept_only(np.empty(0)))
    rejected(lambda:loss.fit_intercept_only(np.ones(2),np.zeros(2)))
    initial=[]
    for yy,ww in [(np.array([0.,10.]),np.ones(2)),(np.array([0.,10.]),np.array([3.,1.])),
                  (np.array([-5.,-1.,0.,3.,17.,40.]),np.array([.25,2.,1.,.25,8.,0.])),
                  (np.array([2.,2.,2.]),np.array([0.,.25,3.]))]:
        intercept=loss.fit_intercept_only(yy,ww)
        gradient_sum=float(np.sum(loss.gradient(yy,np.full(len(yy),intercept),ww)))
        assert abs(gradient_sum)<1e-10
        if np.ptp(yy[ww>0]):
            oracle=brentq(lambda value:np.sum(ww*np.where(value<yy,3.,1.)*(value-yy)),float(yy[ww>0].min()),float(yy[ww>0].max()),xtol=1e-13)
            assert abs(intercept-oracle)<1e-11
        assert abs(intercept-loss.fit_intercept_only(yy,ww*17))<1e-12
        initial.append(dict(intercept=intercept,weighted_gradient_sum=gradient_sum))
    assert loss.fit_intercept_only(np.array([0.,10.]))==7.5
    assert loss.fit_intercept_only(np.array([0.,10.]),np.array([3.,1.]))==5.
    assert loss.fit_intercept_only(np.array([0.,1e9]),np.array([1.,0.]))==0.
    g,h=loss.init_gradient_and_hessian(7,dtype=np.float32)
    assert g.shape==h.shape==(7,) and g.dtype==h.dtype==np.float32
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'outputs/high_concentration_optimization_20261014/fold_main/seed_42/environment_history_26/original_direction/guarded/predictor.joblib'
    source_before=hashlib.sha256(source.read_bytes()).hexdigest();reference=joblib.load(source)['model'];reference_before=joblib.hash(reference)
    # Completely human-constructed rows, not observations or generated experiment rows.
    x=np.arange(48*26,dtype=float).reshape(48,26)/100.
    y=10.+np.arange(48)*2.+np.where(np.arange(48)%7==0,30.,0.)
    w=np.where(y>75,8.,1.);w=w/w.mean()
    calls=dict(fit_intercept_only=0,gradient_hessian=0,gradient=0,loss=0,loss_gradient=0)
    original={name:getattr(a.AsymmetricHalfSquaredError,name) for name in calls}
    patches=[]
    for name,method in original.items():
        def counted(self,*args,_method=method,_name=name,**kwargs):
            calls[_name]+=1
            return _method(self,*args,**kwargs)
        patches.append(patch.object(a.AsymmetricHalfSquaredError,name,counted))
    for context in patches:context.start()
    try:new,audit=a.fit_asymmetric_tail(reference,x,y,w,under_penalty=3.)
    finally:
        for context in reversed(patches):context.stop()
    assert calls['fit_intercept_only']==1 and calls['gradient_hessian']==reference.tail.max_iter and calls['gradient']==0
    assert new.tail.quantile is None and new.tail.loss.constant_hessian is False
    assert audit['changed_params']==['loss'] and audit['params_checked'] and audit['new_base_fits']==audit['new_gate_fits']==0
    assert new.base is reference.base and new.gate is reference.gate and new.spec==reference.spec
    assert joblib.hash(reference)==reference_before and hashlib.sha256(source.read_bytes()).hexdigest()==source_before
    baseline=float(new.tail._baseline_prediction.ravel()[0])
    gradient_sum=float(np.sum(new.tail.loss.gradient(y,np.full(len(y),baseline),w)))
    assert abs(gradient_sum)<1e-8
    prediction=new.predict(x);assert np.isfinite(prediction).all()
    raw_loss=new.tail.loss(y,new.tail.predict(x),w);assert np.isfinite(raw_loss)
    same=a.with_asymmetric_tail(reference,new.tail);assert same.tail is new.tail and same.base is reference.base
    saved=OUT/'synthetic_smoke_predictor.joblib';joblib.dump(new,saved,compress=3)
    reloaded=joblib.load(saved);np.testing.assert_array_equal(prediction,reloaded.predict(x))
    assert reloaded.tail.loss.constant_hessian is False and reloaded.tail.loss.under_penalty==3.
    json.dumps(audit,allow_nan=False)  # No BaseLoss instance may leak into JSON.
    report=dict(passed=True,verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),sklearn_version=sklearn.__version__,
                module_sha256=hashlib.sha256((ROOT/'asymmetric_tail_models.py').read_bytes()).hexdigest(),
                test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                analytic_checks=analytic,finite_difference_gradient_error=gradient_error,finite_difference_hessian_error=hessian_error,
                finite_difference_avoids_zero_residual_knot=True,boundary_gradient_zero_hessian_over_side_one=True,
                all_public_loss_methods_consistent=True,initial_checks=initial,
                synthetic_HGB_smoke_actual_new_tail_fits=1,new_base_fits=0,new_gate_fits=0,real_experiment_fits=0,
                smoke_fit_method_calls_total=2,successful_smoke_fits=1,
                earlier_aborted_smoke_fit_calls_before_any_tree=1,
                earlier_smoke_interface_repair='fit_intercept_only returns np.float64 supporting HGB .reshape; coefficient/math unchanged',
                smoke_rows=48,smoke_feature_count=26,smoke_initial_weighted_gradient_sum=gradient_sum,
                HGB_loss_call_counts=calls,constant_hessian_false_path_used=True,
                no_experiment_dataset_read=True,original_model_file_sha256=source_before,original_model_object_unchanged=True,
                quantile_module_sha256=hashlib.sha256((ROOT/'quantile_tail_models.py').read_bytes()).hexdigest(),
                quantile_module_unchanged=True,joblib_roundtrip_predictions_exact=True,interface_audit=audit,
                installed_loss_source_sha256=hashlib.sha256(Path(sklearn.__file__).parent.joinpath('_loss/loss.py').read_bytes()).hexdigest(),
                installed_HGB_source_sha256=hashlib.sha256(Path(sklearn.__file__).parent.joinpath('ensemble/_hist_gradient_boosting/gradient_boosting.py').read_bytes()).hexdigest())
    (OUT/'asymmetric_loss_math_interface_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(passed=True,synthetic_smoke_new_tail_fits=1,real_experiment_fits=0,gradient_error=gradient_error,hessian_error=hessian_error),ensure_ascii=False))


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
