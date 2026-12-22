"""Small convex OOF calibration models; no model fitting occurs on import."""
import itertools
import numpy as np

RIDGE=.01
ETA=.2
PHYSICAL_NAMES=['contrast_NO2','contrast_DI','contrast_RI_proxy']
KINDS=['C','A','P']
FEASIBILITY_TOL=1e-9
OBJECTIVE_TIE_RTOL=1e-12
KKT_TOL=1e-7


def jsonable(value):
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [jsonable(v) for v in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value


def statistics(chemistry,y,base):
    chemistry=np.asarray(chemistry,float);y=np.asarray(y,float);base=np.asarray(base,float)
    assert chemistry.shape==(len(y),3) and y.shape==base.shape and len(y)>0
    assert np.isfinite(chemistry).all() and np.isfinite(y).all() and np.isfinite(base).all()
    mean=chemistry.mean(axis=0);scale=chemistry.std(axis=0,ddof=0);s=float(np.std(y-base,ddof=0))
    if not (scale>0).all() or not s>0:raise ValueError('Own legal meta rows must have positive chemistry and residual scales.')
    return dict(mean=mean,scale=scale,s=np.asarray(s))


def design(pD,pR,base,chemistry,stats,kind):
    assert kind in KINDS
    pD=np.asarray(pD,float);pR=np.asarray(pR,float);base=np.asarray(base,float);chemistry=np.asarray(chemistry,float)
    assert pD.shape==pR.shape==base.shape and chemistry.shape==(len(base),3)
    assert (pD>=0).all() and (pR>=0).all() and (base>=0).all()
    s=float(stats['s']);assert s>0
    h=np.column_stack([(pD-base)/s,(pR-base)/s])
    if kind!='C':h=np.column_stack([h,np.ones(len(base)),(chemistry-stats['mean'])/stats['scale']])
    assert np.isfinite(h).all();return h


def project_triangle(value):
    value=np.asarray(value,float);assert value.shape==(2,)
    positive=np.maximum(value,0)
    if positive.sum()<=1:return positive
    a=float(np.clip((value[0]-value[1]+1)/2,0,1));return np.array([a,1-a])


def objective_gradient(theta,h,q,kind):
    theta=np.asarray(theta,float);h=np.asarray(h,float);q=np.asarray(q,float)
    assert kind in KINDS and h.shape==(len(q),2 if kind=='C' else 6) and theta.shape==(h.shape[1],)
    residual=h@theta-q;mse=float(np.mean(residual**2));gradient=2*h.T@residual/len(q)
    ridge=0.;sign=0.;active=[]
    if kind!='C':
        physical=theta[3:6];ridge=float(RIDGE*np.dot(physical,physical));gradient[3:6]+=2*RIDGE*physical
        active=np.array([physical[0]<0,physical[1]>0,physical[2]<0])
        eta=ETA if kind=='P' else 0.;sign=float(eta*np.sum(physical[active]**2));gradient[3:6]+=2*eta*physical*active
    projected=theta[:2]-project_triangle(theta[:2]-gradient[:2])
    kkt=max(float(abs(projected).max()),float(abs(gradient[2:]).max()) if len(theta)>2 else 0.)
    return dict(objective=mse+ridge+sign,mse=mse,ridge_term=ridge,sign_penalty=sign,gradient=gradient,
        gradient_Linf=float(abs(gradient).max()),alpha_projected_gradient=projected,KKT_Linf=kkt,
        actual_active_regime=np.asarray(active,bool))


def alpha_faces():
    return [('interior',np.zeros(2),np.eye(2)),
        ('alphaD_zero',np.zeros(2),np.array([[0.],[1.]])),
        ('alphaR_zero',np.zeros(2),np.array([[1.],[0.]])),
        ('sum_one',np.array([1.,0.]),np.array([[-1.],[1.]])),
        ('vertex_base',np.array([0.,0.]),np.empty((2,0))),
        ('vertex_D',np.array([1.,0.]),np.empty((2,0))),
        ('vertex_R',np.array([0.,1.]),np.empty((2,0)))]


def solve(h,q,kind):
    """Enumerate 7 triangle faces and (P only) 8 smooth sign regimes.

    Candidate tie resolution is deterministic; no uniqueness of coefficients
    or strict positive definiteness of the full Hessian is asserted.
    """
    h=np.asarray(h,float);q=np.asarray(q,float)
    assert kind in KINDS and h.shape==(len(q),2 if kind=='C' else 6) and len(q)>0
    assert np.isfinite(h).all() and np.isfinite(q).all()
    n,p=h.shape;regimes=list(itertools.product([False,True],repeat=3)) if kind=='P' else [()]
    candidates=[];feasible=[]
    for active in regimes:
        penalty=np.zeros(p)
        if kind!='C':penalty[3:6]=RIDGE+(ETA*np.asarray(active,bool) if kind=='P' else 0.)
        rows=np.diag(np.sqrt(penalty))[penalty>0]
        augmented=np.vstack([h/np.sqrt(n),rows]);target=np.r_[q/np.sqrt(n),np.zeros(len(rows))]
        for face,c_alpha,t_alpha in alpha_faces():
            if kind=='C':c=c_alpha.copy();transform=t_alpha.copy()
            else:
                c=np.r_[c_alpha,np.zeros(4)];transform=np.zeros((6,t_alpha.shape[1]+4))
                transform[:2,:t_alpha.shape[1]]=t_alpha;transform[2:,t_alpha.shape[1]:]=np.eye(4)
            lhs=augmented@transform;rhs=target-augmented@c
            if lhs.shape[1]:
                beta,_,rank,singular=np.linalg.lstsq(lhs,rhs,rcond=None)
            else:beta=np.empty(0);rank=0;singular=np.empty(0)
            theta=c+transform@beta;normal=lhs.T@(lhs@beta-rhs)
            normal_error=float(abs(normal).max()) if len(normal) else 0.
            alpha=theta[:2];triangle=bool(alpha.min()>=-FEASIBILITY_TOL and alpha.sum()<=1+FEASIBILITY_TOL)
            signs=True
            if kind=='P':
                violation=np.array([-theta[3],theta[4],-theta[5]])
                signs=bool(np.all(np.where(active,violation>=-FEASIBILITY_TOL,violation<=FEASIBILITY_TOL)))
            evaluation=objective_gradient(theta,h,q,kind)
            candidate=dict(face=face,assumed_active_regime=list(active),theta=theta,triangle_consistent=triangle,
                sign_consistent=signs,rank=int(rank),free_dimensions=lhs.shape[1],singular_values=singular,
                normal_equation_Linf=normal_error,**evaluation)
            index=len(candidates);candidates.append(candidate)
            normal_limit=KKT_TOL*(1+float(np.linalg.norm(lhs,ord=2))*float(np.linalg.norm(rhs))) if lhs.shape[1] else KKT_TOL
            if triangle and signs and normal_error<=normal_limit:feasible.append(index)
    if not feasible:raise RuntimeError('No consistent triangle/sign candidate.')
    best=min(candidates[i]['objective'] for i in feasible);tie=OBJECTIVE_TIE_RTOL*(1+abs(best))
    tied=[i for i in feasible if candidates[i]['objective']<=best+tie]
    selected=min(tied,key=lambda i:(float(np.linalg.norm(candidates[i]['theta'])),tuple(candidates[i]['theta']),i))
    result=candidates[selected]
    limit=KKT_TOL*(1+float(abs(h.T@q/n).max())+float(abs(result['theta']).max()))
    if result['KKT_Linf']>limit:raise RuntimeError(f'Original hinge/triangle KKT failed: {result["KKT_Linf"]} > {limit}')
    assert len(candidates)==(56 if kind=='P' else 7)
    return dict(kind=kind,theta=result['theta'].copy(),objective=result['objective'],mse=result['mse'],ridge_term=result['ridge_term'],
        sign_penalty=result['sign_penalty'],gradient=result['gradient'].copy(),KKT_Linf=result['KKT_Linf'],KKT_limit=limit,
        actual_active_regime=result['actual_active_regime'].copy(),selected_face=result['face'],selected_candidate=selected,
        candidate_systems=len(candidates),feasible_candidates=len(feasible),numerically_tied_candidates=len(tied),
        tie_rule='minimum candidate theta norm then lexicographic theta then enumeration index within fixed objective tolerance',
        full_Hessian_may_be_PSD=True,candidates=candidates)


def predict_raw(pD,pR,base,chemistry,model):
    kind=str(np.asarray(model['kind']).item());h=design(pD,pR,base,chemistry,model,kind)
    return np.asarray(base,float)+float(model['s'])*(h@model['theta'])


def predict(pD,pR,base,chemistry,model):return np.maximum(predict_raw(pD,pR,base,chemistry,model),0)
