"""Independent synthetic-only arithmetic checks for context/pair calibration.

No observation, existing checkpoint or experiment runner is opened. Analytic
factorial designs have orthogonal columns, including context interactions.
"""
from pathlib import Path
import hashlib,json,itertools
import numpy as np
import context_pair_meta_models_20261019 as subject

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'diagnostics/context_pair_review_20261019'
ARMS=['S_scale','I_context','K_pair_context','KP_pair_context_soft']
DIMS=dict(zip(ARMS,[7,10,13,13]));SIGNS=np.array([1.,-1.,1.])


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def project(z):
    z=np.asarray(z,float);points=[np.zeros(2),np.array([1.,0.]),np.array([0.,1.]),
        np.array([np.clip(z[0],0,1),0.]),np.array([0.,np.clip(z[1],0,1)])]
    t=np.clip((1+z[0]-z[1])/2,0,1);points.append(np.array([t,1-t]))
    if z.min()>=0 and z.sum()<=1:points.append(z.copy())
    return min(points,key=lambda p:float(np.dot(p-z,p-z))).copy()


def oracle(theta,H,q,arm):
    theta=np.asarray(theta,float);error=H@theta-q;mse=float(np.dot(error,error)/len(q))
    g=2*np.mean(H*error[:,None],axis=0);ridge=.01*float(np.dot(theta[3:],theta[3:]));g[3:]+=.02*theta[3:]
    slopes=np.tile(theta[4:7],(len(H),1))
    if len(theta)>=10:slopes+=H[:,3,None]*theta[None,7:10]
    excess=np.maximum(-slopes*SIGNS,0);penalty=0.
    if arm==ARMS[-1]:
        penalty=.2*float(np.sum(excess**2)/len(q))
        g[4:7]+=-.4*SIGNS*excess.mean(0)
        g[7:10]+=-.4*SIGNS*(H[:,3,None]*excess).mean(0)
    pg=theta[:2]-project(theta[:2]-g[:2]);kkt=max(float(abs(pg).max()),float(abs(g[2:]).max()))
    return dict(objective=mse+ridge+penalty,mse=mse,ridge_term=ridge,sign_penalty=penalty,gradient=g,KKT_Linf=kkt,slopes=slopes,
        conditional_violation_counts=(excess>0).sum(0),conditional_violation_fraction=(excess>0).mean(0))


def checked_solve(H,q,arm):
    result=subject.solve(H,q,arm);theta=result['theta'];value=oracle(theta,H,q,arm)
    assert result['accepted'] and result['optimizer_success'] and result['feasible'] and result['finite'],(arm,result)
    assert result['actual_optimization_problems']==1 and result['restarts']==0
    np.testing.assert_array_equal(result['initial_theta'],np.zeros(H.shape[1]))
    assert result['fixed_settings']==dict(method='SLSQP',maxiter=2000,ftol=1e-14)
    limit=1e-7*(1+float(abs(H.T@q/len(q)).max())+float(abs(theta).max()))
    np.testing.assert_allclose(result['KKT_limit'],limit,atol=0,rtol=0)
    assert value['KKT_Linf']<=limit
    assert theta[:2].min()>=-1e-9 and theta[:2].sum()<=1+1e-9
    for key in ['objective','mse','ridge_term','sign_penalty','KKT_Linf']:
        np.testing.assert_allclose(result[key],value[key],atol=1e-11,rtol=1e-10)
    np.testing.assert_allclose(result['gradient'],value['gradient'],atol=1e-11,rtol=1e-10)
    np.testing.assert_array_equal(result['conditional_violation_counts'],value['conditional_violation_counts'])
    return result


def main():
    assert not (DEST/'synthetic_mathcheck.json').exists()
    factors=np.asarray(list(itertools.product([-1.,1.],repeat=9)))
    bz=factors[:,2];z=factors[:,3:6]
    H13=np.column_stack([factors[:,:2],np.ones(len(factors)),bz,z,bz[:,None]*z,factors[:,6:9]])
    np.testing.assert_allclose(H13.T@H13/len(H13),np.eye(13),atol=1e-14,rtol=1e-14)
    alpha_targets=[(.2,.3),(-.4,.35),(.45,-.4),(.8,.7),(-.5,-.3),(2.,-.6),(-.6,2.)]
    cases=[];max_theta=0.;problems=0
    for i,alpha in enumerate(alpha_targets):
        target=np.array([*alpha,.2,.15,.8,-.7,.9,.1,-.12,.14,.2,-.15,.1])
        for arm in ARMS:
            H=H13[:,:DIMS[arm]];truth=target[:H.shape[1]];q=H@truth
            expected=truth.copy();expected[:2]=project(np.asarray(alpha));expected[3:]/=1.01
            # Preferred signs hold across bz=+-1, so KP's penalty is inactive.
            result=checked_solve(H,q,arm);problems+=1;error=float(abs(result['theta']-expected).max());assert error<3e-6
            max_theta=max(max_theta,error);cases.append(dict(case='triangle_'+str(i),arm=arm,max_theta_error=error,KKT=result['KKT_Linf'],iterations=result['iterations']))
    for i,active in enumerate(itertools.product([False,True],repeat=3)):
        gamma=np.array([-.8 if active[0] else .8,.7 if active[1] else -.7,-.9 if active[2] else .9])
        target=np.array([.25,.3,.2,.15,*gamma,.1,-.12,.14,.2,-.15,.1]);q=H13@target
        expected=target.copy();expected[3:]/=1.01
        for j,on in enumerate(active):
            expected[4+j]=target[4+j]/(1.01+.2*on)
            expected[7+j]=target[7+j]/(1.01+.2*on)
        result=checked_solve(H13,q,ARMS[-1]);problems+=1;error=float(abs(result['theta']-expected).max());assert error<3e-6
        max_theta=max(max_theta,error);cases.append(dict(case='constant_regime_'+str(i),arm=ARMS[-1],max_theta_error=error,KKT=result['KKT_Linf'],iterations=result['iterations']))
    # Conditional signs vary within the same chemical slope, half at each bz.
    target=np.array([.25,.3,.2,.15,0.,0.,0.,.6,.6,.6,.2,-.15,.1]);q=H13@target
    expected=target.copy();expected[3:]/=1.01
    for j,sign in enumerate(SIGNS):
        normal=np.array([[1.11,-sign*.1],[-sign*.1,1.11]])
        expected[[4+j,7+j]]=np.linalg.solve(normal,np.array([0.,.6]))
    mixed=checked_solve(H13,q,ARMS[-1]);problems+=1
    np.testing.assert_allclose(mixed['theta'],expected,atol=3e-6,rtol=3e-6)
    np.testing.assert_array_equal(mixed['conditional_violation_counts'],np.full(3,len(H13)//2))
    # Degenerate expert/intercept columns: optimum value is identifiable even
    # when an individual expert coefficient is not uniquely identified.
    degenerate=[]
    for arm in ARMS:
        H=H13[:,:DIMS[arm]].copy();H[:,:2]=1.
        truth=np.zeros(H.shape[1]);truth[2]=.3;truth[3]=.2;truth[4:7]=[.4,-.5,.6]
        q=H@truth;expected=truth.copy();expected[3:]/=1.01
        result=checked_solve(H,q,arm);problems+=1
        np.testing.assert_allclose(H@result['theta'],H@expected,atol=3e-6,rtol=3e-6)
        degenerate.append(dict(arm=arm,KKT=result['KKT_Linf'],theta=result['theta'].tolist()))
    rng=np.random.default_rng(20261019);finite=[];constraint_errors=[];jensen=0.
    for arm in ARMS:
        H=H13[:,:DIMS[arm]];q=rng.normal(size=len(H))
        for theta in [rng.normal(size=H.shape[1]),np.zeros(H.shape[1])]:
            value=oracle(theta,H,q,arm);actual=subject.objective_gradient(theta,H,q,arm)
            np.testing.assert_allclose(actual['gradient'],value['gradient'],atol=1e-12,rtol=1e-12)
            np.testing.assert_array_equal(subject.conditional_slopes(theta,H,arm),value['slopes'])
            for j in range(len(theta)):
                plus=theta.copy();minus=theta.copy();plus[j]+=1e-6;minus[j]-=1e-6
                derivative=(oracle(plus,H,q,arm)['objective']-oracle(minus,H,q,arm)['objective'])/2e-6
                error=abs(derivative-value['gradient'][j]);assert error<1e-6
                finite.append(dict(arm=arm,index=j,error=error))
                cons=(subject.constraint_values(plus)-subject.constraint_values(minus))/2e-6
                constraint_errors.append(float(abs(cons-subject.constraint_jacobian(theta)[:,j]).max()))
            jac=subject.constraint_jacobian(theta);assert jac.shape==(3,len(theta))
        for _ in range(5):
            a=rng.normal(size=H.shape[1]);b=rng.normal(size=H.shape[1]);a[:2]=project(a[:2]);b[:2]=project(b[:2]);t=.37
            gap=oracle(t*a+(1-t)*b,H,q,arm)['objective']-(t*oracle(a,H,q,arm)['objective']+(1-t)*oracle(b,H,q,arm)['objective'])
            assert gap<=1e-12;jensen=max(jensen,gap)
    assert max(constraint_errors)<1e-8
    # Context standardization and observable design are independent of q/y.
    base=rng.uniform(30,140,37);kappa=rng.normal(size=(37,3))*[2.,4.,8.]+[1.,-2.,3.]
    stats=subject.context_statistics(base,kappa)
    np.testing.assert_array_equal(stats['kappa_mean'],kappa.mean(0));np.testing.assert_array_equal(stats['kappa_scale'],kappa.std(0,ddof=0))
    assert float(stats['b_mean'])==float(base.mean()) and float(stats['b_scale'])==float(base.std(ddof=0))
    oldH=rng.normal(size=(37,6));oldH[:,2]=1.;bz=(base-base.mean())/base.std(ddof=0)
    standard_z=oldH[:,3:6];canonical=np.column_stack([oldH[:,:3],bz,standard_z,bz[:,None]*standard_z,(kappa-kappa.mean(0))/kappa.std(0,ddof=0)])
    clipping=0
    for arm in ARMS:
        H=subject.design(oldH,base,kappa,stats,arm);np.testing.assert_array_equal(H,canonical[:,:DIMS[arm]])
        theta=rng.normal(size=H.shape[1]);theta[:2]=project(theta[:2]);theta[2]=-15.
        raw=base+20*(H@theta);pred=np.maximum(raw,0)
        np.testing.assert_array_equal(subject.predict_raw(H,base,20.,theta),raw);np.testing.assert_array_equal(subject.predict(H,base,20.,theta),pred)
        clipping+=int((raw<0).sum());y=np.maximum(base+rng.normal(size=len(base)),0)
        assert np.sum((pred-y)**2)<=np.sum((raw-y)**2)+1e-8
        # Partial derivative of explicit terms only, with expert inputs frozen.
        for j in range(3):
            plus=oldH.copy();minus=oldH.copy();plus[:,3+j]+=1e-6;minus[:,3+j]-=1e-6
            hp=subject.design(plus,base,kappa,stats,arm);hm=subject.design(minus,base,kappa,stats,arm)
            derivative=((hp-hm)@theta)/2e-6
            np.testing.assert_allclose(derivative,oracle(theta,H,np.zeros(len(H)),arm)['slopes'][:,j],atol=1e-8,rtol=1e-8)
    # Algebra for the planned peer-only pair feature, checked without importing
    # a runner or using a target-city PM value.
    peer_pm=rng.normal(size=(23,2));peer_chem=rng.normal(size=(23,2,3))
    pair=(peer_pm[:,0]-peer_pm[:,1])[:,None]*(peer_chem[:,0]-peer_chem[:,1])/4
    covariance=(peer_pm[:,:,None]*peer_chem).mean(1)-peer_pm.mean(1)[:,None]*peer_chem.mean(1)
    np.testing.assert_allclose(pair,covariance,atol=1e-14,rtol=1e-14)
    swapped=(peer_pm[:,1]-peer_pm[:,0])[:,None]*(peer_chem[:,1]-peer_chem[:,0])/4
    np.testing.assert_array_equal(pair,swapped)
    result=dict(verified=True,actual_experiment_fits=0,actual_observation_files_opened=0,training_runner_imported=False,
        synthetic_single_start_optimization_problems=problems,analytic_triangle_faces=7,analytic_constant_sign_regimes=8,
        mixed_context_sign_case=True,analytic_max_theta_error=max_theta,degenerate_cases=degenerate,
        finite_difference_parameter_checks=len(finite),max_finite_difference_error=max(r['error'] for r in finite),
        max_constraint_jacobian_error=max(constraint_errors),convexity_Jensen_cases=20,max_positive_Jensen_gap=jensen,
        population_scalers_and_all_4_designs_checked=True,partial_chemical_slopes_checked=True,
        pair_covariance_algebra_and_peer_swap_invariance_checked=True,pair_runner_implementation_not_yet_executed=True,
        floor_forward_checked=True,synthetic_clipped_values=clipping,
        fixed_settings=dict(ftol=1e-14,maxiter=2000,initial='zero',restarts=0,success_feasible_scaledKKT_required=True),
        module_sha256=sha(ROOT/'context_pair_meta_models_20261019.py'),checker_sha256=sha(__file__),analytic_cases=cases)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'synthetic_mathcheck.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='analytic_cases'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
