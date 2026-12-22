"""Seven-parameter regional correction with optional proxy sign preference.

Four fold-standardized numeric inputs and three unpenalized city onehots.
The sign preference is a statistical proxy, not conservation or the patent GAN
loss. Convex squared-hinge regularization is solved by all eight active sets.
"""
from itertools import product
import numpy as np

NUMERIC_NAMES=['other_PM_mean','contrast_NO2','contrast_DI','contrast_RI_proxy']
PHYSICAL_INDICES=[1,2,3]
RIDGE=1e-3
ETA=.2


def statistics(z,absolute_y,spatial_base):
    z=np.asarray(z,dtype=np.float64)
    absolute_y=np.asarray(absolute_y,dtype=np.float64)
    spatial_base=np.asarray(spatial_base,dtype=np.float64)
    assert z.ndim==2 and z.shape[1]==4 and absolute_y.shape==spatial_base.shape==(len(z),)
    assert np.isfinite(z).all() and np.isfinite(absolute_y).all() and np.isfinite(spatial_base).all()
    mean=z.mean(axis=0);scale=z.std(axis=0,ddof=0)
    s_res=float((absolute_y-spatial_base).std(ddof=0))
    if not ((scale>0).all() and s_res>0):
        raise ValueError('Fold numeric scales and residual standard deviation must be positive; no silent fallback.')
    return dict(mean=mean,scale=scale,s_res=s_res)


def design(z,city_onehot,mean,scale):
    z=np.asarray(z,dtype=np.float64);city_onehot=np.asarray(city_onehot,dtype=np.float64)
    mean=np.asarray(mean,dtype=np.float64);scale=np.asarray(scale,dtype=np.float64)
    assert z.ndim==2 and z.shape[1]==4 and city_onehot.shape==(len(z),3)
    assert mean.shape==scale.shape==(4,) and (scale>0).all()
    assert np.isin(city_onehot,[0.,1.]).all() and np.equal(city_onehot.sum(axis=1),1.).all()
    h=np.column_stack([(z-mean)/scale,city_onehot])
    assert np.isfinite(h).all()
    return h


def objective_gradient(h,target,theta,eta=0.,ridge=RIDGE):
    h=np.asarray(h,dtype=np.float64);target=np.asarray(target,dtype=np.float64);theta=np.asarray(theta,dtype=np.float64)
    assert h.shape==(len(target),7) and theta.shape==(7,) and len(target)>0
    residual=h@theta-target
    violation=np.array([-theta[1],theta[2],-theta[3]])
    penalty=float(eta*np.maximum(violation,0.).dot(np.maximum(violation,0.)))
    mse=float(residual.dot(residual)/len(target));ridge_term=float(ridge*theta[:4].dot(theta[:4]))
    gradient=2*h.T@residual/len(target)
    gradient[:4]+=2*ridge*theta[:4]
    for j,active in zip(PHYSICAL_INDICES,violation>0):
        if active:gradient[j]+=2*eta*theta[j]
    return dict(objective=mse+ridge_term+penalty,mse=mse,ridge_term=ridge_term,sign_penalty=penalty,
                gradient=gradient,gradient_Linf=float(np.abs(gradient).max()),
                actual_active_regime=(violation>0).tolist())


def solve(h,target,eta=0.,ridge=RIDGE):
    """Fit one convex seven-parameter model; return every considered regime."""
    h=np.asarray(h,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    assert h.shape==(len(target),7) and len(target)>0 and np.isfinite(h).all() and np.isfinite(target).all()
    assert eta>=0 and ridge>0
    gram=h.T@h/len(target);rhs=h.T@target/len(target)
    candidates=[];regimes=[(False,False,False)] if eta==0 else list(product([False,True],repeat=3))
    tolerance=1e-10
    for regime in regimes:
        penalty=np.zeros(7);penalty[:4]=ridge
        for j,active in zip(PHYSICAL_INDICES,regime):
            if active:penalty[j]+=eta
        normal=gram+np.diag(penalty)
        minimum_eigenvalue=float(np.linalg.eigvalsh(normal).min())
        if minimum_eigenvalue<=0:raise ArithmeticError('Baseline normal matrix is not strictly positive definite.')
        theta=np.linalg.solve(normal,rhs)
        violation=np.array([-theta[1],theta[2],-theta[3]])
        feasible=bool(all(value>=-tolerance if active else value<=tolerance for active,value in zip(regime,violation))) if eta else True
        details=objective_gradient(h,target,theta,eta,ridge)
        candidates.append(dict(regime=list(regime),theta=theta,consistent=feasible,
            minimum_eigenvalue=minimum_eigenvalue,condition_number=float(np.linalg.cond(normal)),
            normal_equation_residual_Linf=float(np.abs(normal@theta-rhs).max()),**details))
    feasible=[(i,row) for i,row in enumerate(candidates) if row['consistent']]
    if not feasible:raise ArithmeticError('No consistent active set; no fallback or coefficient clipping.')
    selected_index,selected=min(feasible,key=lambda item:(item[1]['objective'],item[0]))
    if selected['gradient_Linf']>1e-8*(1+float(np.abs(rhs).max())):
        raise ArithmeticError('Convex optimum stationarity check failed.')
    return dict(theta=selected['theta'].copy(),selected_candidate=selected_index,
                objective=selected['objective'],mse=selected['mse'],ridge_term=selected['ridge_term'],
                sign_penalty=selected['sign_penalty'],gradient=selected['gradient'].copy(),
                gradient_Linf=selected['gradient_Linf'],actual_active_regime=selected['actual_active_regime'],
                candidates=candidates,linear_systems_solved=len(candidates),
                active_consistency_tolerance=tolerance,eta=float(eta),ridge=float(ridge))


def predict(z,city_onehot,model):
    """Known base plus learned correction; no clipping, target or future input."""
    z=np.asarray(z,dtype=np.float64)
    h=design(z,city_onehot,model['mean'],model['scale'])
    return z[:,0]+(h@np.asarray(model['theta'],dtype=np.float64))*float(model['s_res'])


def jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    return value
