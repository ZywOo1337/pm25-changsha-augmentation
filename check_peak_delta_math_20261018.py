"""Explicit NumPy forward/backprop for the additive weather-change branch."""
import numpy as np


def _array(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)


def vjp(x,state,derivative):
    s={k:_array(v) for k,v in state.items()}
    first=x[:,:26]@s['layers.0.weight'].T+s['layers.0.bias']+x[:,26:]@s['delta.weight'].T
    h1=np.maximum(first,0);second=h1@s['layers.2.weight'].T+s['layers.2.bias'];h2=np.maximum(second,0)
    z=(h2@s['layers.4.weight'].T+s['layers.4.bias'])[:,0]+float(s['offset'])
    raw=np.logaddexp(z,0)*float(s['y_span']);norm=(raw-float(s['y_min']))/float(s['y_span'])
    sigmoid=np.exp(-np.logaddexp(0,-z));d3=(derivative*sigmoid)[:,None]
    d2=(d3@s['layers.4.weight'])*(second>0);d1=(d2@s['layers.2.weight'])*(first>0)
    grad={}
    for name,d,h in [('layers.0',d1,x[:,:26]),('layers.2',d2,h1),('layers.4',d3,h2)]:
        grad[name+'.weight']=d.T@h;grad[name+'.bias']=d.sum(0)
    grad['delta.weight']=d1.T@x[:,26:]
    return norm,raw,grad


def positive_forward_gradient(x,y,weight,state):
    pred,_,_=vjp(x,state,np.zeros(len(x)))
    derivative=2*(pred-y)*weight/weight.sum()
    pred,raw,g=vjp(x,state,derivative)
    return float(np.dot(weight,(pred-y)**2)/weight.sum()),pred,raw,g


def composite(state,rx,ry,ax,ay,px,nx,margin,weight,lam):
    x=np.concatenate([rx,ax]);y=np.r_[ry,ay];w=np.r_[np.ones(len(ry)),np.full(len(ay),.1)]
    point,_,_,grad=positive_forward_gradient(x,y,w,state)
    pp,_,_=vjp(px,state,np.zeros(len(px)));pn,_,_=vjp(nx,state,np.zeros(len(nx)))
    violation=np.maximum(margin-(pp-pn),0)
    pair=float(np.dot(weight,violation**2)/weight.sum()) if lam else 0.
    if lam:
        derivative=-2*weight*violation/weight.sum()
        _,_,pg=vjp(np.concatenate([px,nx]),state,np.r_[derivative,-derivative])
        grad={n:g+lam*pg[n] for n,g in grad.items()}
    return point+lam*pair,point,pair,grad
