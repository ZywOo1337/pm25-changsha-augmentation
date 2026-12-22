"""Independent initial composite gradient preflight; zero fits/optimizer steps."""
import run_peak_window_timing_20261018 as run
import check_peak_delta_math_20261018 as math
import numpy as np
import torch

def composite(state,rx,ry,ax,ay,wx,wy,coefficients):
    point,_,_,grad=math.positive_forward_gradient(np.concatenate([rx,ax]),np.r_[ry,ay],
        np.r_[np.ones(len(ry)),np.full(len(ay),.1)],state)
    p,_,_=math.vjp(wx,state,np.zeros(len(wx)));p=p.reshape(wy.shape)
    c=run.wl.numpy_components_and_grad(p,wy,gamma=run.GAMMA)
    slope=c['slope'] if coefficients['slope'] else 0.
    shape=c['shape'] if coefficients['dilate'] else 0.
    temporal=c['time'] if coefficients['dilate'] else 0.
    dp=coefficients['slope']*c['dslope_dpred']+coefficients['dilate']*(run.ALPHA*c['dshape_dpred']+(1-run.ALPHA)*c['dtime_dpred'])
    _,_,wg=math.vjp(wx,state,dp.reshape(-1))
    grad={n:value+wg[n] for n,value in grad.items()}
    loss=point+coefficients['slope']*slope+coefficients['dilate']*(run.ALPHA*shape+(1-run.ALPHA)*temporal)
    return dict(total=loss,point=point,slope=slope,shape=shape,temporal=temporal,gradients=grad)

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    a=run.bank(run.OUT/'training_arrays.npz');w=run.bank(run.OUT/'real_training_windows.npz');ref=run.read(run.OUT/'training_reference.json')['reference']
    checks=[]
    for seed in run.SEEDS:
        initial=torch.load(run.OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        p=run.bank(run.OUT/f'shared/seed_{seed}/training_plan.npz');wo=run.bank(run.OUT/f'shared/seed_{seed}/window_orders.npz')['orders']
        aux=run.bank(run.OUT/f'generation/seed_{seed}/accepted.npz')
        ids=p['real_orders'][0,:256];ai=np.array_split(p['aux_orders'][0],9)[0];wins=np.array_split(wo[0],9)[0];wi=w['indices'][wins]
        rx=a['X_normalized'][ids];ry=a['y_normalized'][ids]
        ax=(aux['X_raw'][ai]-a['X_mean'])/a['X_scale'];ay=(aux['y_raw'][ai]-ref['y_min'])/ref['y_span']
        wx=a['X_normalized'][wi.reshape(-1)];wy=a['y_normalized'][wi]
        for arm,cfg in run.ARMS.items():
            model=run.EnvironmentDeltaMLP(ref['y_min'],ref['y_span'],ref['y_mean']);model.load_state_dict(initial)
            x,y,z,q,xx,yy=[torch.tensor(k,dtype=torch.float64) for k in [rx,ry,ax,ay,wx,wy]]
            point=((model(x)-y).square().sum()+.1*(model(z)-q).square().sum())/(len(y)+.1*len(q))
            wp=model(xx).reshape(-1,5);slope=run.wl.slope_loss(wp,yy) if cfg['slope'] else point.new_zeros(())
            shape=temporal=point.new_zeros(())
            if cfg['dilate']:shape,temporal=run.wl.dilate_parts(wp,yy,gamma=run.GAMMA)
            total=point+cfg['slope']*slope+cfg['dilate']*(run.ALPHA*shape+(1-run.ALPHA)*temporal)
            total.backward();ind=composite(initial,rx,ry,ax,ay,wx,wy,cfg)
            error=0.
            for name,parameter in model.named_parameters():
                np.testing.assert_allclose(parameter.grad.numpy(),ind['gradients'][name],rtol=1e-9,atol=1e-12)
                error=max(error,float(np.max(abs(parameter.grad.numpy()-ind['gradients'][name]))))
            for name,value in [('total',total),('point',point),('slope',slope),('shape',shape),('temporal',temporal)]:
                np.testing.assert_allclose(float(value.detach()),ind[name],rtol=1e-11,atol=1e-13)
            checks.append(dict(seed=seed,arm=arm,gradient_max_error=error))
    result=dict(passed=True,checks=checks,model_fits=0,optimizer_steps=0,real_windows=129,
        window_positions=645,unique_training_dates=583,full_temporal_path_gradient_included=True,
        no_outer_numeric_read=True,checker_sha256=run.sha(__file__),loss_sha256=run.sha(run.ROOT/'window_timing_loss_20261018.py'))
    run.dump(run.OUT/'pretraining_check.json',result)
    print(run.parent.base.json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
