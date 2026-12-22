"""Zero-fit reconstruction checks, separate from the experiment runner."""
from pathlib import Path
import hashlib
import json
import run_experiment  # Initialize compatible local scientific runtime first.
import numpy as np
import torch
from sequence_context_model_20261018 import SequenceContextMLP
import sequence_context_math_20261018 as math

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/synchronous_state_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def main():
    torch.set_num_threads(1)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz')
    w=bank(OUT/'context_build_witness.npz');ref=read(OUT/'training_reference.json')['reference']
    assert w['prefix_dates'][-1]=='2022-02-28' and len(w['prefix_dates'])==2557
    assert np.array_equal(np.diff(w['prefix_dates'].astype('datetime64[D]')),np.ones(2556,dtype='timedelta64[D]'))
    assert max(a['dates'])=='2021-02-21' and max(v['dates'])=='2022-02-28'
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv']:
        assert sha(OUT/name)==sha(OLD/name),name
    contexts={}
    for label,ids in [('train',a['endpoint_ids']),('validation',w['validation_ids'])]:
        c=bank(OUT/f'{label}_context.npz');contexts[label]=c
        hist=ids[:,None]-np.arange(7,0,-1)[None,:]
        np.testing.assert_array_equal(hist,w[label+'_env_ids'])
        np.testing.assert_array_equal(hist,w[label+'_pm_ids'])
        assert (hist<ids[:,None]).all() and (hist[:, -1]==ids-1).all()
        expected=np.concatenate([((w['prefix_env'][hist]-a['X_mean'][:20])/a['X_scale'][:20]).transpose(0,2,1),
                ((w['prefix_pm'][hist]-ref['y_min'])/ref['y_span'])[:,None,:]],axis=1)
        np.testing.assert_array_equal(expected,c['normalized21'])
        sd=np.broadcast_to(expected.std(axis=2)[:,:,None],expected.shape)
        mu=np.broadcast_to(expected.mean(axis=2)[:,:,None],expected.shape)
        np.testing.assert_array_equal(c['ordered'],np.concatenate([expected,sd],axis=1))
        np.testing.assert_array_equal(c['pooled'],np.concatenate([mu,sd],axis=1))
        target=a if label=='train' else v
        np.testing.assert_array_equal(w['prefix_dates'][ids],target['dates'])
        np.testing.assert_array_equal(w['prefix_pm'][ids],target['y_raw'])
        np.testing.assert_array_equal(w['prefix_pm'][hist[:,-1]],target['X_raw'][:,20])
    gradient_max=forward_max=0.
    for seed in [42,2026,3407]:
        for name in ['predictor_initial.pt','training_plan.npz']:
            assert sha(OUT/f'shared/seed_{seed}'/name)==sha(OLD/f'shared/seed_{seed}'/name)
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz')
        assert sha(OUT/f'generation/seed_{seed}/accepted.npz')==sha(OLD/f'generation/seed_{seed}/accepted.npz')
        ac=bank(OUT/f'generation/seed_{seed}/context.npz')
        np.testing.assert_array_equal(ac['normalized21'],contexts['train']['normalized21'][aux['source_positions']])
        assert len(aux['y_raw'])==109
        model=SequenceContextMLP(ref['y_min'],ref['y_span'],ref['y_mean'])
        state=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True);model.load_state_dict(state)
        assert torch.count_nonzero(state['context_head.weight'])==0
        xt=torch.from_numpy(a['X_normalized'][:16]);c=torch.from_numpy(contexts['train']['ordered'][:16])
        with torch.no_grad():
            np.testing.assert_array_equal(model.raw_output(xt,c).numpy(),model.raw_output(xt).numpy())
        # Exercise learned fusion and all gradient paths on copies only, no updates.
        rng=np.random.default_rng(seed+181042)
        with torch.no_grad():model.context_head.weight.copy_(torch.from_numpy(rng.normal(0,.01,(64,16))))
        target=torch.from_numpy(a['y_normalized'][:16]);pred=model(xt,c);loss=(pred-target).square().mean()
        loss.backward();s={k:q.detach().numpy().copy() for k,q in model.state_dict().items()}
        val,norm,raw,grads=math.positive_forward_gradient(xt.numpy(),c.numpy(),target.numpy(),np.ones(16),s)
        np.testing.assert_allclose(val,float(loss.detach()),atol=1e-13,rtol=1e-11)
        for name,p in model.named_parameters():
            np.testing.assert_allclose(grads[name],p.grad.numpy(),atol=2e-12,rtol=2e-10)
            gradient_max=max(gradient_max,float(np.max(abs(grads[name]-p.grad.numpy()))))
        assert np.max(abs(grads['layers.0.weight'][:,20:26]))>1e-8
        forward_max=max(forward_max,float(np.max(abs(norm-pred.detach().numpy()))))
    protected=read(OUT/'legacy_protection_hashes.json')
    for p,h in protected.items():assert sha(p)==h,p
    result=dict(passed=True,new_model_fits=0,optimizer_steps=0,
        endpoint_arrays_initialization_orders_and_GAN_endpoints_identical=True,
        every_history_environment_PM_pair_same_date=True,no_current_or_future_history=True,
        synthetic_history_exact_native_copy=True,full_PM_gradient_paths_present=True,
        numpy_gradient_max_error=gradient_max,numpy_forward_max_error=forward_max,
        real_rows=2178,validation_rows=365,synthetic_rows_per_seed=109,
        numeric_cap='2022-02-28',outer_evaluation=False,legacy_files_protected=len(protected),
        checker_sha256=sha(__file__))
    (OUT/'pretraining_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
