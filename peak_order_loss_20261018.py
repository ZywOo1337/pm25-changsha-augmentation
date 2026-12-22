"""Local true-peak ordering supervision, real chronology only.

Not DILATE: a small explicit pairwise squared-hinge engineering intervention.
Each training true high-run peak is contrasted with lower observed neighbours
within +/-2days. Neighbouring training labels define supervision only; inference
still takes each day's own available features, without future predictions.
"""
from __future__ import annotations
import numpy as np
import torch


def build_pairs(y,dates,y_span):
    y=np.asarray(y,float);dates=np.asarray(dates,dtype='datetime64[D]')
    assert len(y)==len(dates) and np.all(np.diff(dates)==np.timedelta64(1,'D'))
    high=y>75
    starts=np.flatnonzero(high&~np.r_[False,high[:-1]])
    ends=np.flatnonzero(high&~np.r_[high[1:],False])
    peaks=np.array([lo+int(np.argmax(y[lo:hi+1])) for lo,hi in zip(starts,ends)],int)
    rows=[]
    for peak in peaks:
        for offset in [-2,-1,1,2]:
            neighbour=peak+offset
            if 0<=neighbour<len(y) and y[peak]>y[neighbour]:
                rows.append((peak,neighbour,.5*(y[peak]-y[neighbour])/y_span,max(y[peak]-75.,1.)))
    if not rows:raise ValueError('No positive training peak-neighbour gaps')
    a=np.asarray(rows,float)
    return dict(peak_indices=a[:,0].astype(np.int64),neighbour_indices=a[:,1].astype(np.int64),
                margin=a[:,2],weight=a[:,3],high_run_peaks=peaks)


def peak_order_loss(predicted_peak,predicted_neighbour,margin,weight):
    """Normalized output difference, half-true-gap margin, excess-weighted mean."""
    if predicted_peak.shape!=predicted_neighbour.shape or margin.shape!=weight.shape or margin.shape!=predicted_peak.shape:
        raise ValueError('Aligned one-dimensional pair tensors required')
    if len(weight)==0 or (weight<=0).any():raise ValueError('Nonempty positive weights required')
    violation=torch.relu(margin-(predicted_peak-predicted_neighbour))
    return (weight*violation.square()).sum()/weight.sum()


def numpy_loss_gradient(peak,neighbour,margin,weight):
    """Independent elementary gradient for smoke/witness verification."""
    peak,neighbour,margin,weight=map(lambda x:np.asarray(x,float),(peak,neighbour,margin,weight))
    v=np.maximum(margin-(peak-neighbour),0.)
    loss=float(np.sum(weight*v*v)/np.sum(weight))
    dp=-2*weight*v/np.sum(weight)
    return loss,dp,-dp


def synthetic_check():
    p=torch.tensor([.1,.7,.2],dtype=torch.float64,requires_grad=True)
    q=torch.tensor([.3,.1,.2],dtype=torch.float64,requires_grad=True)
    m=torch.tensor([.1,.2,.05],dtype=torch.float64);w=torch.tensor([1.,2.,3.],dtype=torch.float64)
    loss=peak_order_loss(p,q,m,w);loss.backward()
    expected,gp,gq=numpy_loss_gradient(p.detach().numpy(),q.detach().numpy(),m.numpy(),w.numpy())
    np.testing.assert_allclose(float(loss.detach()),expected,rtol=1e-14,atol=1e-15)
    np.testing.assert_allclose(p.grad,gp,rtol=1e-14,atol=1e-15)
    np.testing.assert_allclose(q.grad,gq,rtol=1e-14,atol=1e-15)
    before=float(loss.detach())
    after=float(peak_order_loss((p-.1*p.grad).detach(),(q-.1*q.grad).detach(),m,w))
    assert after<before and gp[0]<0 and gq[0]>0 and gp[1]==gq[1]==0
    pairs=build_pairs([20,90,120,100,30,85,20],np.arange('2020-01-01','2020-01-08',dtype='datetime64[D]'),100.)
    np.testing.assert_array_equal(pairs['high_run_peaks'],[2,5])
    return dict(passed=True,synthetic_only=True,model_fits=0,optimizer_steps=0,
                loss_before=before,loss_after_gradient_step=after,gradient_matches_numpy=True,
                true_high_run_peak_construction=True)
