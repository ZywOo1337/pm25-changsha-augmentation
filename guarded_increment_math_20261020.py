"""Small convex update with empirical error constraints, no generalization guarantee."""
import numpy as np
from scipy.optimize import minimize,nnls

def objective(theta,H,q,V,eta):
    error=H@theta-q
    bad=np.maximum(-(V@theta),0)
    return float(np.mean(error**2)+eta*np.sum(bad**2)),2*H.T@error/len(q)-2*eta*V.T@bad

def inequalities(theta,H,q,C,s,high):
    """g <= 0; all/ordinary/high squared error, ordinary exceedance surrogate."""
    error=H@theta-q;values=[];grad=[]
    for mask in [np.ones(len(q),bool),~high,high]:
        assert mask.any()
        values.append(np.mean(error[mask]**2-q[mask]**2))
        grad.append(2*H[mask].T@error[mask]/mask.sum())
    clean=~high
    current=np.maximum((C[clean]-75)/s+H[clean]@theta,0)
    baseline=np.maximum((C[clean]-75)/s,0)
    values.append(np.mean(current**2-baseline**2))
    grad.append(2*H[clean].T@current/clean.sum())
    return np.asarray(values),np.asarray(grad)

def solve(H,q,V,C,s,high,eta):
    n=H.shape[1]
    fun=lambda x:objective(x,H,q,V,eta)
    con=lambda x:inequalities(x,H,q,C,s,high)
    sol=minimize(lambda x:fun(x)[0],np.zeros(n),jac=lambda x:fun(x)[1],method='SLSQP',bounds=[(0,1)]*n,
        constraints=[dict(type='ineq',fun=lambda x:-con(x)[0],jac=lambda x:-con(x)[1])],
        options=dict(maxiter=2000,ftol=1e-12,disp=False))
    theta=sol.x;g,j=con(theta);f,df=fun(theta)
    allg=np.r_[g,-theta,theta-1];allj=np.vstack([j,-np.eye(n),np.eye(n)])
    active=np.flatnonzero(allg>=-1e-7)
    dual=np.zeros(len(allg))
    if len(active):dual[active]=nnls(allj[active].T,-df,maxiter=10000)[0]
    stationarity=float(np.max(abs(df+allj.T@dual)))
    complementarity=float(np.max(abs(allg*dual)))
    feasibility=float(max(0,allg.max()))
    valid=bool(sol.success and feasibility<=1e-8 and stationarity<=1e-6 and complementarity<=1e-7)
    return dict(theta=theta,objective=f,baseline_objective=fun(np.zeros(n))[0],constraint_values=g,
        dual=dual,all_constraint_values=allg,stationarity=stationarity,complementarity=complementarity,
        feasibility=feasibility,solver_success=bool(sol.success),solver_message=str(sol.message),iterations=int(sol.nit),verified=valid)
