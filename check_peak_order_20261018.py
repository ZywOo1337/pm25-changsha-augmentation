"""Independent NumPy composite objective/gradient before training; zero fits."""
from pathlib import Path
import json
import hashlib
import audit_seasonal_pilot_20261017 as maths
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_timing_priority_20261018'
OLD=ROOT/'outputs/projected_history_hybrid_20261017'


def vjp(x,state,derivative):
    s={k:maths.tensor_numpy(v) for k,v in state.items()}
    z1=x@s['layers.0.weight'].T+s['layers.0.bias'];h1=np.maximum(z1,0)
    z2=h1@s['layers.2.weight'].T+s['layers.2.bias'];h2=np.maximum(z2,0)
    z=(h2@s['layers.4.weight'].T+s['layers.4.bias'])[:,0]+float(s['offset'])
    normalized=np.logaddexp(z,0)-float(s['y_min'])/float(s['y_span'])
    sigmoid=np.exp(-np.logaddexp(0,-z))
    d3=(derivative*sigmoid)[:,None];d2=(d3@s['layers.4.weight'])*(z2>0);d1=(d2@s['layers.2.weight'])*(z1>0)
    grads={}
    for n,d,h in [('layers.0',d1,x),('layers.2',d2,h1),('layers.4',d3,h2)]:
        grads[n+'.weight']=d.T@h;grads[n+'.bias']=d.sum(0)
    return normalized,grads


def composite(state,rx,ry,ax,ay,px,nx,margin,weight,lam):
    x=np.concatenate([rx,ax]);y=np.r_[ry,ay];w=np.r_[np.ones(len(ry)),np.full(len(ay),.1)]
    point,_,_,grad=maths.positive_forward_gradient(x,y,w,state)
    pp,_=vjp(px,state,np.zeros(len(px)));npred,_=vjp(nx,state,np.zeros(len(nx)))
    violation=np.maximum(margin-(pp-npred),0)
    pair=float(np.dot(weight,violation**2)/weight.sum()) if lam else 0.
    if lam:
        derivative=-2*weight*violation/weight.sum()
        _,pg=vjp(np.concatenate([px,nx]),state,np.r_[derivative,-derivative])
        grad={n:g+lam*pg[n] for n,g in grad.items()}
    return point+lam*pair,point,pair,grad


def main():
    import run_peak_timing_priority_20261018 as runner
    import peak_order_loss_20261018 as loss
    torch.set_num_threads(1)
    with np.load(OUT/'training_arrays.npz') as z:a={k:z[k].copy() for k in z.files}
    with np.load(OUT/'real_peak_pairs.npz') as z:p={k:z[k].copy() for k in z.files}
    y=a['y_raw'];edges=np.diff(np.r_[False,y>75,False].astype(int))
    peaks=np.array([l+np.argmax(y[l:h+1]) for l,h in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)-1)])
    pairs=[(k,k+d) for k in peaks for d in [-2,-1,1,2] if 0<=k+d<len(y) and y[k]>y[k+d]]
    np.testing.assert_array_equal(p['peak_indices'],np.array(pairs)[:,0]);np.testing.assert_array_equal(p['neighbour_indices'],np.array(pairs)[:,1])
    span=runner.read(OUT/'training_reference.json')['reference']['y_span']
    np.testing.assert_array_equal(p['margin'],.5*(y[p['peak_indices']]-y[p['neighbour_indices']])/span)
    np.testing.assert_array_equal(p['weight'],np.maximum(y[p['peak_indices']]-75,1))
    assert len(peaks)==129 and len(pairs)==504
    max_error=0.
    with threadpool_limits(limits=1):
        for seed in runner.SEEDS:
            for name in ['predictor_initial.pt','training_plan.npz']:
                assert runner.sha(OUT/f'shared/seed_{seed}'/name)==runner.sha(OLD/f'shared/seed_{seed}'/name)
            assert runner.sha(OUT/f'generation/seed_{seed}/accepted.npz')==runner.sha(OLD/f'generation/seed_{seed}/arm_R1/accepted.npz')
            state=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
            with np.load(OUT/f'shared/seed_{seed}/training_plan.npz') as z:ids=z['real_orders'][0,:256];auxids=np.array_split(z['aux_orders'][0],9)[0]
            with np.load(OUT/f'shared/seed_{seed}/pair_orders.npz') as z:pairids=np.array_split(z['orders'][0],9)[0]
            with np.load(OUT/f'generation/seed_{seed}/accepted.npz') as z:aux={k:z[k].copy() for k in z.files}
            ref=runner.read(OUT/'training_reference.json')['reference']
            for mask in [False,True]:
                x=a['X_normalized'].copy();ax=(aux['X_raw']-a['X_mean'])/a['X_scale']
                if mask:x[:,-6:]=0;ax[:,-6:]=0
                arrays=[x[ids],a['y_normalized'][ids],ax[auxids],(aux['y_raw'][auxids]-ref['y_min'])/ref['y_span'],
                        x[p['peak_indices'][pairids]],x[p['neighbour_indices'][pairids]],p['margin'][pairids],p['weight'][pairids]]
                ts=[torch.tensor(v,dtype=torch.float64) for v in arrays]
                model=runner.base.PositiveEndpointMLP(ref['y_min'],ref['y_span'],ref['y_mean']);model.load_state_dict(state)
                point=((model(ts[0])-ts[1]).square().sum()+.1*(model(ts[2])-ts[3]).square().sum())/(len(ids)+.1*len(auxids))
                pair=loss.peak_order_loss(model(ts[4]),model(ts[5]),ts[6],ts[7]);value=point+.5*pair
                value.backward();expected,_,_,grad=composite(state,*arrays,.5)
                max_error=max(max_error,abs(float(value.detach())-expected))
                for n,param in model.named_parameters():
                    np.testing.assert_allclose(param.grad,grad[n],atol=1e-12,rtol=1e-10)
                    max_error=max(max_error,float(np.max(abs(param.grad.numpy()-grad[n]))))
    for path,d in runner.read(OUT/'prepared_source_hashes.json').items():assert runner.sha(path)==d,path
    result=dict(passed=True,training_high_runs=129,real_training_pairs=504,composite_objective_gradient_max_error=max_error,
        both_feature_masks_all_seeds_checked=True,new_model_fits=0,optimizer_steps=0,
        validation_arrays_read=False,raw_source_reads=0,peak_pairs_independent_reconstruction=True,
        checker_sha256=runner.sha(__file__),loss_sha256=runner.sha(loss.__file__))
    runner.dump(OUT/'pretraining_check.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
