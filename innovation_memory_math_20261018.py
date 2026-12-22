"""NumPy objectives/VJPs for supervised historical memory; no fitting.

The point-head reverse pass explicitly blocks encoder gradients when requested
while preserving the fusion-head gradient. The memory reverse pass is separate
and uses real examples only. NumPy forward/backprop never calls Torch autograd.
"""
from __future__ import annotations
import numpy as np
import sequence_context_math_20261018 as sequence


def _state(state):
    return {key: sequence._array(value) for key, value in state.items()}


def masked_features(x):
    x = np.asarray(x, dtype=np.float64).copy()
    x[:, 20:26] = 0.
    return x


def memory_vjp(context, state, derivative):
    s = _state(state)
    context = np.asarray(context, dtype=np.float64)
    derivative = np.asarray(derivative, dtype=np.float64)
    za = sequence.causal_conv(context, s['conv_a.weight'], s['conv_a.bias'], 1)
    ha = np.maximum(za, 0)
    zb = sequence.causal_conv(ha, s['conv_b.weight'], s['conv_b.bias'], 2)
    hb = np.maximum(zb, 0)
    memory = (hb[:, :, -1] @ s['memory_head.weight'].T + s['memory_head.bias'])[:, 0]
    gradients = {'memory_head.weight': derivative[None, :] @ hb[:, :, -1],
                 'memory_head.bias': np.array([derivative.sum()])}
    dhb = np.zeros_like(hb)
    dhb[:, :, -1] = derivative[:, None] @ s['memory_head.weight']
    dha, dwb, dbb = sequence.causal_conv_vjp(ha, s['conv_b.weight'], dhb * (zb > 0), 2)
    _, dwa, dba = sequence.causal_conv_vjp(context, s['conv_a.weight'], dha * (za > 0), 1)
    gradients.update({'conv_a.weight': dwa, 'conv_a.bias': dba,
                      'conv_b.weight': dwb, 'conv_b.bias': dbb})
    return memory, gradients


def vjp(x, context, state, derivative, detach_memory=True):
    normalized, raw, gradients = sequence.vjp(masked_features(x), context, state, derivative)
    s = _state(state)
    if detach_memory:
        for name in ('conv_a.weight','conv_a.bias','conv_b.weight','conv_b.bias'):
            gradients[name] = np.zeros_like(s[name])
    for name in ('memory_head.weight','memory_head.bias'):
        gradients[name] = np.zeros_like(s[name])
    return normalized, raw, gradients


def positive_forward_gradient(x, context, y, weight, state, detach_memory=True):
    y, weight = np.asarray(y), np.asarray(weight)
    prediction, _, _ = vjp(x, context, state, np.zeros(len(x)), detach_memory)
    derivative = 2 * weight * (prediction - y) / weight.sum()
    prediction, raw, gradients = vjp(x, context, state, derivative, detach_memory)
    return float(np.dot(weight, (prediction-y)**2) / weight.sum()), prediction, raw, gradients


def memory_forward_gradient(context, target, state):
    target = np.asarray(target, dtype=np.float64)
    prediction, _ = memory_vjp(context, state, np.zeros(len(context)))
    derivative = 2 * (prediction-target) / len(target)
    prediction, gradients = memory_vjp(context, state, derivative)
    return float(np.mean((prediction-target)**2)), prediction, gradients


def composite(state, real_x, real_context, real_y, aux_x, aux_context, aux_y,
              memory_target, detach_memory=True, coefficient=1.):
    """Point MSE(real+.1aux) plus coefficient*real-only memory MSE.

    Return total, point, memory loss and a dictionary for all parameters. The
    caller supplies either normalized current level or true real innovation;
    auxiliary/GAN labels are never used as memory innovation targets.
    """
    x = np.concatenate((real_x, aux_x)); c = np.concatenate((real_context, aux_context))
    y = np.r_[real_y, aux_y]; weights = np.r_[np.ones(len(real_y)), np.full(len(aux_y), .1)]
    point, _, _, gradients = positive_forward_gradient(x, c, y, weights, state, detach_memory)
    memory, _, mg = memory_forward_gradient(real_context, memory_target, state)
    for name, value in mg.items():
        gradients[name] += coefficient * value
    return point+coefficient*memory, point, memory, gradients


def _point_with_fixed_embedding(x, embedding, state):
    """Finite-difference scalar helper for the stop-gradient block semantics."""
    s = _state(state); x = masked_features(x)
    first = x[:, :26] @ s['layers.0.weight'].T + s['layers.0.bias'] + x[:, 26:] @ s['delta.weight'].T
    first += embedding @ s['context_head.weight'].T
    h1 = np.maximum(first,0)
    h2 = np.maximum(h1 @ s['layers.2.weight'].T + s['layers.2.bias'],0)
    z = (h2 @ s['layers.4.weight'].T + s['layers.4.bias'])[:,0] + float(s['offset'])
    raw = np.logaddexp(z,0) * float(s['y_span'])
    return (raw-float(s['y_min']))/float(s['y_span'])


def self_check():
    import hashlib
    from pathlib import Path
    import sklearn
    import torch
    from innovation_memory_model_20261018 import InnovationMemoryMLP
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.manual_seed(181031); rng = np.random.default_rng(181031)
    model = InnovationMemoryMLP(2.,198.,35.)
    # Nonzero fusion makes both the blocked and unblocked routes exercised.
    with torch.no_grad():
        model.context_head.weight.copy_(torch.tensor(rng.normal(0,.1,(64,16)),dtype=torch.float64))
    x = rng.normal(size=(6,46)); context = rng.normal(size=(6,42,7))
    truth = rng.normal(size=6); level_target = rng.normal(size=4); delta_target = rng.normal(0,.3,size=4)
    xt, ct, yt = [torch.tensor(v,dtype=torch.float64) for v in (x,context,truth)]
    state = {name:value.detach().numpy().copy() for name,value in model.state_dict().items()}
    weights = np.r_[np.ones(4),np.full(2,.1)]
    frozen_embedding = model.context_features(ct)[:,:,-1].detach().numpy().copy()
    with torch.no_grad():
        assert torch.equal(model(xt,ct,True),model(xt,ct,False))
        altered=xt.clone();altered[:,20:26]+=100.
        assert torch.equal(model(xt,ct),model(altered,ct))
        assert (model.raw_output(xt,ct)>=0).all()
    tests=[]; max_gradient_error=0.; finite_difference_max_error=0.
    for detach in (True,False):
        # Point-only encoder gradients must be absent with stop-gradient.
        value=((model(xt,ct,detach)-yt).square()*torch.tensor(weights)).sum()/weights.sum()
        cg=torch.autograd.grad(value,[model.conv_a.weight,model.conv_b.weight],allow_unused=True)
        if detach:assert all(v is None for v in cg)
        else:assert all(v is not None and torch.max(abs(v))>1e-8 for v in cg)
        for target_name,target in [('level',level_target),('delta',delta_target)]:
            model.zero_grad(set_to_none=True)
            point=((model(xt,ct,detach)-yt).square()*torch.tensor(weights)).sum()/weights.sum()
            memory=(model.memory_output(ct[:4])-torch.tensor(target)).square().mean()
            loss=point+memory;loss.backward()
            total_np,point_np,memory_np,gradients=composite(state,x[:4],context[:4],truth[:4],x[4:],context[4:],truth[4:],target,detach)
            np.testing.assert_allclose([total_np,point_np,memory_np],[float(q.detach()) for q in (loss,point,memory)],atol=2e-13,rtol=2e-12)
            assert set(gradients)=={name for name,_ in model.named_parameters()}
            for name,param in model.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(),name
                expected=param.grad.detach().numpy()
                np.testing.assert_allclose(gradients[name],expected,atol=2e-12,rtol=2e-10)
                max_gradient_error=max(max_gradient_error,float(np.max(abs(gradients[name]-expected))))
            assert np.count_nonzero(gradients['layers.0.weight'][:,20:26])==0
            if detach:
                _,_,memory_grads=memory_forward_gradient(context[:4],target,state)
                for name in ('conv_a.weight','conv_a.bias','conv_b.weight','conv_b.bias'):
                    np.testing.assert_array_equal(gradients[name],memory_grads[name])
            def numerical_scalar():
                if detach:
                    p=_point_with_fixed_embedding(x,frozen_embedding,state)
                else:
                    p=vjp(x,context,state,np.zeros(6),False)[0]
                m=memory_vjp(context[:4],state,np.zeros(4))[0]
                return np.dot(weights,(p-truth)**2)/weights.sum()+np.mean((m-target)**2)
            finite_errors={};epsilon=1e-6
            for name in ('conv_a.weight','conv_a.bias','conv_b.weight','conv_b.bias',
                         'context_head.weight','memory_head.weight','memory_head.bias','delta.weight'):
                index=np.unravel_index(np.argmax(abs(gradients[name])),gradients[name].shape)
                assert abs(gradients[name][index])>1e-8,(name,'not exercised')
                original=state[name][index]
                state[name][index]=original+epsilon;plus=numerical_scalar()
                state[name][index]=original-epsilon;minus=numerical_scalar()
                state[name][index]=original
                fd=(plus-minus)/(2*epsilon)
                np.testing.assert_allclose(fd,gradients[name][index],atol=2e-9,rtol=2e-6)
                finite_errors[name]=float(abs(fd-gradients[name][index]))
                finite_difference_max_error=max(finite_difference_max_error,finite_errors[name])
            tests.append(dict(detach_memory=detach,target=target_name,point_loss=point_np,memory_loss=memory_np,
                              finite_difference_errors=finite_errors))
    return dict(passed=True,new_model_fits=0,optimizer_steps=0,real_data_reads=0,
        cases=tests,all_parameter_gradients_checked=True,nonzero_fusion_head=True,
        point_encoder_gradient_blocking_explicitly_checked=True,
        stop_gradient_finite_difference_uses_fixed_point_embedding=True,
        direct_PM_columns_have_zero_effect_and_weight_gradient=True,
        raw_output_is_absolute_nonnegative=True,real_memory_only=True,
        max_numpy_autograd_gradient_error=max_gradient_error,
        finite_difference_max_error=finite_difference_max_error,
        trainable_parameters=sum(p.numel() for p in model.parameters()),
        source_hashes={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                       for p in (__file__,__import__('innovation_memory_model_20261018').__file__)})


if __name__=='__main__':
    import json
    print(json.dumps(self_check(),ensure_ascii=False,indent=2))
