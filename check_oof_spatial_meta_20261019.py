"""Independent synthetic-only verification of convex OOF meta arithmetic.

No experiment arrays, models, runner, or observation files are opened. Analytic
orthogonal cases cover seven triangle faces and eight physics sign regimes.
"""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
from scipy.optimize import minimize
import oof_spatial_meta_models_20261019 as implementation

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'diagnostics/oof_spatial_meta_review_20261019'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def project_oracle(z):
    z=np.asarray(z,float)
    candidates=[np.array([0.,0.]),np.array([1.,0.]),np.array([0.,1.]),
                np.array([0.,np.clip(z[1],0,1)]),np.array([np.clip(z[0],0,1),0.])]
    t=np.clip((1+z[0]-z[1])/2,0,1);candidates.append(np.array([t,1-t]))
    if z.min()>=0 and z.sum()<=1:candidates.append(z.copy())
    return min(candidates,key=lambda x:float(np.dot(x-z,x-z))).copy()


def objective(theta,H,q,kind):
    theta=np.asarray(theta,float);error=H@theta-q
    mse=float(np.dot(error,error)/len(q));grad=2*np.mean(H*error[:,None],axis=0)
    ridge=sign=0.
    if kind!='C':
        gamma=theta[3:6];ridge=float(.01*np.dot(gamma,gamma));grad[3:6]+=.02*gamma
        violation=np.array([-gamma[0],gamma[1],-gamma[2]])
        excess=np.maximum(violation,0);eta=.2 if kind=='P' else 0.
        sign=float(eta*np.dot(excess,excess));grad[3:6]+=2*eta*excess*np.array([-1.,1.,-1.])
    pg=theta[:2]-project_oracle(theta[:2]-grad[:2])
    kkt=max(float(abs(pg).max()),float(abs(grad[2:]).max()) if len(theta)>2 else 0.)
    return dict(objective=mse+ridge+sign,mse=mse,ridge_term=ridge,sign_penalty=sign,gradient=grad,KKT_Linf=kkt)


def check_candidates(result,H,q,kind):
    assert result['candidate_systems']==len(result['candidates'])==(56 if kind=='P' else 7)
    errors={'objective':0.,'gradient':0.,'normal':0.}
    for candidate in result['candidates']:
        theta=np.asarray(candidate['theta']);details=objective(theta,H,q,kind)
        for key in ['objective','mse','ridge_term','sign_penalty']:
            error=abs(candidate[key]-details[key]);errors['objective']=max(errors['objective'],error)
            np.testing.assert_allclose(candidate[key],details[key],atol=1e-10,rtol=1e-10)
        errors['gradient']=max(errors['gradient'],float(abs(candidate['gradient']-details['gradient']).max()))
        np.testing.assert_allclose(candidate['gradient'],details['gradient'],atol=1e-10,rtol=1e-10)
        # Tangent stationarity uses the assumed quadratic, even for rejected regimes.
        g=2*H.T@(H@theta-q)/len(q)
        if kind!='C':
            penalty=np.full(3,.01)
            if kind=='P':penalty+=.2*np.asarray(candidate['assumed_active_regime'],bool)
            g[3:6]+=2*penalty*theta[3:6]
        face=candidate['face']
        if face=='interior':tangent=g
        elif face=='alphaD_zero':tangent=g[1:]
        elif face=='alphaR_zero':tangent=np.r_[g[0],g[2:]]
        elif face=='sum_one':tangent=np.r_[g[1]-g[0],g[2:]]
        else:tangent=g[2:]
        normal=float(abs(tangent).max()/2) if len(tangent) else 0.
        errors['normal']=max(errors['normal'],normal)
        assert normal<1e-9
        np.testing.assert_allclose(candidate['normal_equation_Linf'],normal,atol=1e-10,rtol=1e-6)
        assert candidate['triangle_consistent']==bool(theta[:2].min()>=-1e-9 and theta[:2].sum()<=1+1e-9)
        if kind=='P':
            v=np.array([-theta[3],theta[4],-theta[5]])
            valid=all(value>=-1e-9 if active else value<=1e-9 for value,active in zip(v,candidate['assumed_active_regime']))
            assert candidate['sign_consistent']==valid
    selected=result['candidates'][result['selected_candidate']]
    np.testing.assert_array_equal(result['theta'],selected['theta'])
    check=objective(result['theta'],H,q,kind)
    assert check['KKT_Linf']<1e-8 and check['KKT_Linf']<=result['KKT_limit']
    np.testing.assert_allclose(result['KKT_Linf'],check['KKT_Linf'],atol=1e-10,rtol=1e-7)
    return errors


def solve_checked(H,q,kind):
    # Instrument only this process to distinguish candidates from actual LS calls.
    original=np.linalg.lstsq;calls=[]
    def counted(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    np.linalg.lstsq=counted
    try:result=implementation.solve(H,q,kind)
    finally:np.linalg.lstsq=original
    assert len(calls)=={'C':4,'A':7,'P':56}[kind]
    error=check_candidates(result,H,q,kind)
    return result,error,len(calls)


def main():
    assert not (DEST/'synthetic_mathcheck.json').exists()
    rng=np.random.default_rng(20261019);N=96
    centered=rng.normal(size=(N,5));centered-=centered.mean(0)
    Q=np.linalg.qr(centered,mode='reduced')[0]*np.sqrt(N)
    H=np.zeros((N,6));H[:,2]=1.;H[:,[0,1,3,4,5]]=Q
    np.testing.assert_allclose(H.T@H/N,np.eye(6),atol=1e-14,rtol=1e-14)
    alpha_targets=[(.2,.3),(-.4,.35),(.45,-.4),(.8,.7),(-.5,-.3),(2.,-.6),(-.6,2.)]
    rows=[];systems=calls=0;max_theta=max_objective=max_gradient=max_normal=0.
    for i,target in enumerate(alpha_targets):
        q=H[:,:2]@target;expected=project_oracle(np.array(target))
        result,errors,count=solve_checked(H[:,:2],q,'C');calls+=count;systems+=7
        delta=float(abs(result['theta']-expected).max());assert delta<1e-10
        max_theta=max(max_theta,delta);rows.append(dict(case='triangle_'+str(i),kind='C',expected_theta=expected.tolist(),theta=result['theta'].tolist(),KKT=result['KKT_Linf']))
        max_objective=max(max_objective,errors['objective']);max_gradient=max(max_gradient,errors['gradient']);max_normal=max(max_normal,errors['normal'])
    for i,active in enumerate(itertools.product([False,True],repeat=3)):
        alpha=np.array(alpha_targets[i%7]);gamma=np.array([-.7 if active[0] else .7,.5 if active[1] else -.5,-.9 if active[2] else .9])
        target=np.r_[alpha,.25,gamma];q=H@target
        results={}
        for kind in ['A','P']:
            expected=np.r_[project_oracle(alpha),.25,gamma/(1+.01+(.2*np.asarray(active) if kind=='P' else 0.))]
            result,errors,count=solve_checked(H,q,kind);results[kind]=result;calls+=count;systems+=result['candidate_systems']
            delta=float(abs(result['theta']-expected).max());assert delta<1e-10
            max_theta=max(max_theta,delta);max_objective=max(max_objective,errors['objective']);max_gradient=max(max_gradient,errors['gradient']);max_normal=max(max_normal,errors['normal'])
            rows.append(dict(case='sign_'+str(i),kind=kind,expected_theta=expected.tolist(),theta=result['theta'].tolist(),KKT=result['KKT_Linf']))
        # Same H/q includes C exactly at gamma=0, without changing any scaler.
        c,cerr,count=solve_checked(H[:,:2],q,'C');calls+=count;systems+=7
        embedded=objective(np.r_[c['theta'],np.zeros(4)],H,q,'P')
        np.testing.assert_allclose(embedded['objective'],c['objective'],atol=1e-12,rtol=1e-12)
        for kind in ['A','P']:
            assert results[kind]['objective']<=c['objective']+1e-10
            assert results[kind]['mse']<=c['mse']+1e-10
        assert results['A']['objective']<=results['P']['objective']+1e-10
    # Rank deficiency: identify predictions/optimum, not an arbitrary weight norm.
    degenerate=[]
    for kind in ['C','A','P']:
        if kind=='C':h=np.ones((N,2));q=np.full(N,2.);minimum=1.
        else:
            h=H.copy();h[:,:2]=1.;target_gamma=np.array([-.6,.5,-.9]);q=.25+h[:,3:]@target_gamma
            eta=.2 if kind=='P' else 0.;expected_gamma=target_gamma/(1+.01+eta)
            expected=np.r_[0.,0.,.25,expected_gamma];minimum=objective(expected,h,q,kind)['objective']
        result,errors,count=solve_checked(h,q,kind);calls+=count;systems+=result['candidate_systems']
        np.testing.assert_allclose(result['objective'],minimum,atol=1e-10,rtol=1e-10)
        assert any(c['rank']<c['free_dimensions'] for c in result['candidates'])
        degenerate.append(dict(kind=kind,theta=result['theta'].tolist(),objective=result['objective'],expected_objective=minimum,KKT=result['KKT_Linf']))
    # Independent generic optimizer, random correlated designs; synthetic only.
    generic=[]
    random_h=rng.normal(size=(77,6));random_h[:,2]=1.;random_h[:,1]+=.7*random_h[:,0]
    random_q=random_h@np.array([.35,.25,.1,-.6,.7,-.4])+rng.normal(0,.2,77)
    for kind in ['C','A','P']:
        h=random_h[:,:2] if kind=='C' else random_h
        result,errors,count=solve_checked(h,random_q,kind);calls+=count;systems+=result['candidate_systems']
        x0=np.r_[.2,.2,np.zeros(h.shape[1]-2)]
        cons=dict(type='ineq',fun=lambda x:1-x[:2].sum(),jac=lambda x:np.r_[-1.,-1.,np.zeros(len(x)-2)])
        answer=minimize(lambda t:objective(t,h,random_q,kind)['objective'],x0,
            jac=lambda t:objective(t,h,random_q,kind)['gradient'],method='SLSQP',
            bounds=[(0,None),(0,None)]+[(None,None)]*(len(x0)-2),constraints=cons,
            options=dict(maxiter=1000,ftol=1e-13))
        assert answer.success,answer.message
        difference=abs(result['objective']-answer.fun);assert difference<1e-9
        generic.append(dict(kind=kind,success=True,objective_difference=difference))
    finite=[]
    for kind in ['C','A','P']:
        h=random_h[:,:2] if kind=='C' else random_h
        for theta in [rng.normal(size=h.shape[1]),np.r_[.3,.2,np.zeros(h.shape[1]-2)]]:
            expected=objective(theta,h,random_q,kind);actual=implementation.objective_gradient(theta,h,random_q,kind)
            np.testing.assert_allclose(actual['gradient'],expected['gradient'],atol=1e-12,rtol=1e-12)
            for j in range(len(theta)):
                plus=theta.copy();minus=theta.copy();plus[j]+=1e-6;minus[j]-=1e-6
                derivative=(objective(plus,h,random_q,kind)['objective']-objective(minus,h,random_q,kind)['objective'])/2e-6
                difference=abs(derivative-expected['gradient'][j]);assert difference<5e-7
                finite.append(dict(kind=kind,column=j,error=difference))
    for z in rng.normal(size=(100,2))*3:
        np.testing.assert_allclose(implementation.project_triangle(z),project_oracle(z),atol=1e-14,rtol=1e-14)
    chemistry=rng.normal(size=(45,3))*[2.,3.,5.]+[1.,-3.,4.]
    base=rng.uniform(80,120,45);y=base+rng.normal(0,15,45);pd_=np.maximum(base+rng.normal(0,5,45),0);pr=np.maximum(base+rng.normal(0,6,45),0)
    stats=implementation.statistics(chemistry,y,base)
    np.testing.assert_array_equal(stats['mean'],chemistry.mean(0));np.testing.assert_array_equal(stats['scale'],chemistry.std(0,ddof=0))
    assert float(stats['s'])==float((y-base).std(ddof=0));assert (y>=0).all()
    raw_clipped=0
    for kind in ['C','A','P']:
        h=implementation.design(pd_,pr,base,chemistry,stats,kind)
        expected=np.column_stack([(pd_-base)/float(stats['s']),(pr-base)/float(stats['s'])])
        if kind!='C':expected=np.column_stack([expected,np.ones(len(base)),(chemistry-stats['mean'])/stats['scale']])
        np.testing.assert_array_equal(h,expected)
        theta=np.array([.2,.3]) if kind=='C' else np.array([.2,.3,-10.,.2,-.1,.4])
        model=dict(kind=np.asarray(kind),theta=theta,**stats);raw=base+float(stats['s'])*(h@theta)
        np.testing.assert_array_equal(implementation.predict_raw(pd_,pr,base,chemistry,model),raw)
        pred=implementation.predict(pd_,pr,base,chemistry,model);np.testing.assert_array_equal(pred,np.maximum(raw,0))
        assert np.sum((pred-y)**2)<=np.sum((raw-y)**2)+1e-8
        raw_clipped+=int((raw<0).sum())
        if kind=='C':np.testing.assert_allclose(pred,.5*base+.2*pd_+.3*pr,atol=1e-13,rtol=1e-13)
    receipt=dict(verified=True,actual_experiment_fits=0,actual_observation_files_opened=0,training_runner_imported=False,
        analytic_triangle_cases=7,analytic_physics_sign_regimes=8,analytic_solution_max_theta_error=max_theta,
        candidate_checks=systems,actual_lstsq_calls=calls,expected_study_meta_problems=27,expected_study_candidate_checks=630,
        expected_study_actual_lstsq_calls=603,max_candidate_objective_error=max_objective,max_candidate_gradient_error=max_gradient,
        max_candidate_tangent_normal_error=max_normal,rank_deficient_cases=degenerate,independent_SLSQP_synthetic_cases=generic,
        finite_difference_parameter_checks=len(finite),max_finite_difference_error=max(v['error'] for v in finite),
        nested_C_AP_objective_and_data_MSE_checks=True,synthetic_floor_clipped_values=raw_clipped,
        population_scalers_forward_and_floor_checked=True,coefficient_uniqueness_not_claimed=True,
        module_sha256=sha(ROOT/'oof_spatial_meta_models_20261019.py'),checker_sha256=sha(__file__),analytic_cases=rows)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'synthetic_mathcheck.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k!='analytic_cases'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
