"""Fixed context/pair calibration models; one SLSQP run, exact derivatives."""
import numpy as np
from scipy.optimize import minimize

ARMS=['S_scale','I_context','K_pair_context','KP_pair_context_soft']
DIMENSIONS=dict(zip(ARMS,[7,10,13,13]))
PRIMARY=ARMS[-1]
RIDGE=.01
ETA=.2
FTOL=1e-14
MAXITER=2000
KKT_RTOL=1e-7
FEASIBILITY_TOL=1e-9
SIGNS=np.array([1.,-1.,1.])
NAMES=['alphaD','alphaR','gamma0','background','chem_NO2','chem_DI','chem_RI',
       'context_NO2','context_DI','context_RI','pair_NO2','pair_DI','pair_RI']


def jsonable(value):
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [jsonable(v) for v in value]
    if isinstance(value,np.ndarray):return jsonable(value.tolist())
    if isinstance(value,np.generic):return jsonable(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def context_statistics(base,kappa):
    base=np.asarray(base,float);kappa=np.asarray(kappa,float)
    assert kappa.shape==(len(base),3) and len(base)>0 and np.isfinite(base).all() and np.isfinite(kappa).all()
    b_mean=float(base.mean());b_scale=float(base.std(ddof=0));kappa_mean=kappa.mean(axis=0);kappa_scale=kappa.std(axis=0,ddof=0)
    if b_scale<=0 or not (kappa_scale>0).all():raise ValueError('Positive own-meta b and kappa scales required; no fallback.')
    return dict(b_mean=np.asarray(b_mean),b_scale=np.asarray(b_scale),kappa_mean=kappa_mean,kappa_scale=kappa_scale)


def design(old_H,base,kappa,stats,arm):
    old_H=np.asarray(old_H,float);base=np.asarray(base,float);kappa=np.asarray(kappa,float)
    assert arm in ARMS and old_H.shape==(len(base),6) and kappa.shape==(len(base),3)
    np.testing.assert_array_equal(old_H[:,2],np.ones(len(base)))
    bz=(base-float(stats['b_mean']))/float(stats['b_scale']);z=old_H[:,3:6]
    h=np.column_stack([old_H[:,:3],bz,z])
    if DIMENSIONS[arm]>=10:h=np.column_stack([h,bz[:,None]*z])
    if DIMENSIONS[arm]>=13:h=np.column_stack([h,(kappa-stats['kappa_mean'])/stats['kappa_scale']])
    assert h.shape==(len(base),DIMENSIONS[arm]) and np.isfinite(h).all();return h


def project_triangle(alpha):
    alpha=np.asarray(alpha,float);positive=np.maximum(alpha,0)
    if positive.sum()<=1:return positive
    first=float(np.clip((alpha[0]-alpha[1]+1)/2,0,1));return np.array([first,1-first])


def constraint_values(theta):return np.array([theta[0],theta[1],1-theta[0]-theta[1]])
def constraint_jacobian(theta):
    jac=np.zeros((3,len(theta)));jac[0,0]=1.;jac[1,1]=1.;jac[2,:2]=-1.;return jac


def conditional_slopes(theta,h,arm):
    theta=np.asarray(theta,float);h=np.asarray(h,float)
    slopes=np.repeat(theta[None,4:7],len(h),axis=0)
    if DIMENSIONS[arm]>=10:slopes=slopes+h[:,3,None]*theta[None,7:10]
    return slopes


def objective_gradient(theta,h,q,arm):
    theta=np.asarray(theta,float);h=np.asarray(h,float);q=np.asarray(q,float)
    assert arm in ARMS and h.shape==(len(q),DIMENSIONS[arm]) and theta.shape==(h.shape[1],) and len(q)>0
    residual=h@theta-q;mse=float(np.mean(residual**2));gradient=2*h.T@residual/len(q)
    penalized=theta.copy();penalized[:3]=0.;ridge=float(RIDGE*np.dot(penalized,penalized));gradient+=2*RIDGE*penalized
    slopes=conditional_slopes(theta,h,arm);violation=np.maximum(-slopes*SIGNS,0)
    sign_penalty=0.
    if arm==PRIMARY:
        sign_penalty=float(ETA*np.mean(np.sum(violation**2,axis=1)))
        ds=-2*ETA/len(q)*violation*SIGNS
        gradient[4:7]+=ds.sum(axis=0);gradient[7:10]+=(ds*h[:,3,None]).sum(axis=0)
    projected=theta[:2]-project_triangle(theta[:2]-gradient[:2])
    kkt=max(float(abs(projected).max()),float(abs(gradient[2:]).max()))
    return dict(objective=mse+ridge+sign_penalty,mse=mse,ridge_term=ridge,sign_penalty=sign_penalty,gradient=gradient,
        gradient_Linf=float(abs(gradient).max()),alpha_projected_gradient=projected,KKT_Linf=kkt,
        conditional_violation_counts=(violation>0).sum(axis=0),conditional_violation_fraction=(violation>0).mean(axis=0))


def solve(h,q,arm):
    h=np.asarray(h,float);q=np.asarray(q,float)
    assert arm in ARMS and h.shape==(len(q),DIMENSIONS[arm]) and len(q)>0 and np.isfinite(h).all() and np.isfinite(q).all()
    initial=np.zeros(h.shape[1]);history=[]
    def fg(theta):
        value=objective_gradient(theta,h,q,arm);return value['objective'],value['gradient']
    def callback(theta):
        value=objective_gradient(theta,h,q,arm)
        history.append(dict(iteration=len(history)+1,objective=value['objective'],KKT_Linf=value['KKT_Linf'],alpha=theta[:2].copy()))
    result=minimize(fg,initial,jac=True,method='SLSQP',constraints=[dict(type='ineq',fun=constraint_values,jac=constraint_jacobian)],
        callback=callback,options=dict(maxiter=MAXITER,ftol=FTOL,disp=False))
    theta=np.asarray(result.x,float);value=objective_gradient(theta,h,q,arm)
    finite=bool(np.isfinite(theta).all() and np.isfinite(value['gradient']).all() and np.isfinite(value['objective']))
    feasibility=float(np.min(constraint_values(theta)));feasible=finite and feasibility>=-FEASIBILITY_TOL
    limit=KKT_RTOL*(1+float(abs(h.T@q/len(q)).max())+float(abs(theta).max()))
    accepted=bool(result.success and feasible and value['KKT_Linf']<=limit)
    return dict(arm=arm,theta=theta,accepted=accepted,optimizer_success=bool(result.success),optimizer_status=int(result.status),
        optimizer_message=str(result.message),iterations=int(result.nit),function_evaluations=int(result.nfev),
        jacobian_evaluations=int(result.njev),constraint_minimum=feasibility,feasible=bool(feasible),finite=finite,
        KKT_limit=limit,initial_theta=initial,fixed_settings=dict(method='SLSQP',maxiter=MAXITER,ftol=FTOL),
        actual_optimization_problems=1,restarts=0,history=history,**value)


def predict_raw(h,base,s,theta):return np.asarray(base,float)+float(s)*(np.asarray(h,float)@np.asarray(theta,float))
def predict(h,base,s,theta):return np.maximum(predict_raw(h,base,s,theta),0)
