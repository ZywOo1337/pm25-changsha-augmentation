"""Prepared-input, zero-step preflight for real-only historical memory targets.

No raw numerical source read, optimizer construction, step, fit or validation
selection occurs. The corresponding old contexts were independently rebuilt
from the bounded raw prefix by the earlier frozen date/sequence audits.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib
import json
import numpy as np
import sklearn
import pandas as pd
import torch
import innovation_memory_math_20261018 as gm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/innovation_memory_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'
DELTA=ROOT/'outputs/peak_environment_delta_20261018'
ARMS={'L_level':dict(target='level',detach_memory=True),
    'R_delta':dict(target='delta',detach_memory=True),'J_joint':dict(target='delta',detach_memory=False)}
SEEDS=[42,2026,3407]
SOURCES={}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def cp(p):return torch.load(track(p),map_location='cpu',weights_only=False)
def close(a,b,atol=1e-12,rtol=1e-12):
    a=a.detach().cpu().numpy() if hasattr(a,'detach') else np.asarray(a)
    b=b.detach().cpu().numpy() if hasattr(b,'detach') else np.asarray(b)
    np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
    return float(np.max(abs(a-b)))

def verify_setup():
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv',
                 'train_context.npz','validation_context.npz','context_build_witness.npz','context_support.json']:
        assert sha(track(OUT/name))==sha(track(OLD/name)),name
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');ref=js(OUT/'training_reference.json');r=ref['reference']
    tc=bank(OUT/'train_context.npz');vc=bank(OUT/'validation_context.npz');mt=bank(OUT/'real_memory_targets.npz')
    assert a['X_raw'].shape==(2178,46) and v['X_raw'].shape==(365,46)
    np.testing.assert_array_equal(a['dates'],pd.date_range('2015-03-08','2021-02-21').strftime('%Y-%m-%d').to_numpy(str))
    np.testing.assert_array_equal(v['dates'],pd.date_range('2021-03-01','2022-02-28').strftime('%Y-%m-%d').to_numpy(str))
    close(mt['level'],(a['y_raw']-r['y_min'])/r['y_span'],0,0)
    close(mt['delta'],(a['y_raw']-a['X_raw'][:,20])/r['y_span'],0,0)
    close(mt['observed_lag1'],a['X_raw'][:,20],0,0);close(mt['y_span'],r['y_span'],0,0)
    np.testing.assert_array_equal(mt['dates'],a['dates'])
    assert np.any(mt['delta']>0) and np.any(mt['delta']<0)
    support=js(OUT/'memory_support.json');assert support['real_memory_rows']==2178 and support['synthetic_memory_rows']==0
    assert support['masked_policy_feature_indices']==list(range(20,26))
    for target in ['level','delta']:
        s=support['targets'][target];values=mt[target]
        assert s['n']==len(values)
        for key,fn in [('mean',np.mean),('std',np.std),('minimum',np.min),('maximum',np.max)]:close(s[key],fn(values),0,0)
    assert js(ROOT/'diagnostics/sequence_context_review_audit_20261018/audit_receipt.json')['verified']
    assert js(ROOT/'diagnostics/lag_root_cause_20261018/date_alignment_audit.json')['verified']
    for seed in SEEDS:
        initial=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt');old=cp(OLD/f'shared/seed_{seed}/predictor_initial.pt')
        assert set(initial)==set(old)|{'memory_head.weight','memory_head.bias'}
        for key,value in old.items():close(initial[key],value,0,0)
        assert initial['memory_head.weight'].shape==(1,16) and initial['memory_head.bias'].shape==(1,)
        assert torch.count_nonzero(initial['memory_head.weight'])>0
        close(initial['context_head.weight'],np.zeros((64,16)),0,0)
        assert sum(value.numel() for key,value in initial.items() if key.endswith('.weight') or key.endswith('.bias'))==8978
        for path in [f'shared/seed_{seed}/training_plan.npz',f'generation/seed_{seed}/accepted.npz',f'generation/seed_{seed}/context.npz']:
            assert sha(track(OUT/path))==sha(track(OLD/path)),path
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')
        positions=aux['source_positions'];assert positions.min()>=0 and positions.max()<2178
        expected=tc['normalized21'][positions].copy()
        expected[:,:20,-1]=(aux['X_raw'][:,:20]-a['X_mean'][:20])/a['X_scale'][:20]
        close(ac['normalized21'],expected,0,0)
        std=np.repeat(expected.std(axis=2)[:,:,None],7,axis=2)
        close(ac['ordered'],np.concatenate([expected,std],axis=1),0,0)
        close(ac['normalized21'][:,20,:],tc['normalized21'][positions,20,:],0,0)
    cached=csv(OUT/'cached_controls.csv')
    d=csv(DELTA/'validation_metrics.csv');d=d[d.arm.isin(['D_mse','D_p01'])]
    old=csv(OLD/'validation_metrics.csv');old=old[old.arm.isin(['P_pool','O_order'])]
    expected=pd.concat([d,old],ignore_index=True)
    pd.testing.assert_frame_equal(cached.drop(columns='reused'),expected.drop(columns='reused'),check_dtype=False,check_exact=True)
    assert cached.reused.all()
    return a,v,ref,tc,vc,mt,cached

def main():
    from innovation_memory_model_20261018 import InnovationMemoryMLP
    from sequence_context_model_20261018 import SequenceContextMLP
    import run_innovation_memory_20261018 as runner
    assert not (OUT/'training_started.json').exists(),'Preflight must precede training'
    assert not (OUT/'pretraining_check.json').exists(),'No overwrite of completed preflight'
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    protocol=js(OUT/'protocol_before_training.json')['protocol']
    assert protocol==runner.protocol() and protocol['arms']==ARMS and protocol['memory_coefficient']==1.
    assert protocol['primary']=='R_delta' and protocol['matched_control']=='L_level'
    assert protocol['numeric_cap']=='2022-02-28' and protocol['new_predictor_fits']==9 and protocol['new_GAN_fits']==0
    for path,h in js(OUT/'prepared_source_hashes.json').items():assert sha(path)==h,path
    a,v,ref,tc,vc,mt,cached=verify_setup();r=ref['reference']
    synthetic=gm.self_check();assert synthetic['passed'] and synthetic['nonzero_fusion_head']
    checks=[];objective_error=gradient_error=0.
    for seed in SEEDS:
        initial=cp(OUT/f'shared/seed_{seed}/predictor_initial.pt');old=cp(OLD/f'shared/seed_{seed}/predictor_initial.pt')
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')['ordered']
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
        ax=(aux['X_raw']-a['X_mean'])/a['X_scale'];ay=(aux['y_raw']-r['y_min'])/r['y_span']
        model=InnovationMemoryMLP(r['y_min'],r['y_span'],r['y_mean']);model.load_state_dict(initial)
        base=SequenceContextMLP(r['y_min'],r['y_span'],r['y_mean']);base.load_state_dict(old)
        for x,context in [(a['X_normalized'],tc['ordered']),((v['X_raw']-a['X_mean'])/a['X_scale'],vc['ordered']),(ax,ac)]:
            x=torch.tensor(x,dtype=torch.float64);context=torch.tensor(context,dtype=torch.float64)
            masked=x.clone();masked[:,20:26]=0.
            with torch.no_grad():
                p=model.raw_output(x,context,True);assert torch.equal(p,model.raw_output(x,context,False))
                assert torch.equal(p,base.raw_output(masked,context))
                changed=x.clone();changed[:,20:26]+=100.;assert torch.equal(p,model.raw_output(changed,context))
        ids=plan['real_orders'][0,:256];ai=np.array_split(plan['aux_orders'][0],9)[0]
        rx,rc,ry=a['X_normalized'][ids],tc['ordered'][ids],a['y_normalized'][ids]
        sx,sc,sy=ax[ai],ac[ai],ay[ai]
        T=lambda x:torch.tensor(x,dtype=torch.float64)
        for arm,cfg in ARMS.items():
            model.load_state_dict(initial);model.zero_grad(set_to_none=True)
            rp=model(T(rx),T(rc),cfg['detach_memory']);ap=model(T(sx),T(sc),cfg['detach_memory'])
            point=((rp-T(ry)).square().sum()+.1*(ap-T(sy)).square().sum())/(len(ry)+.1*len(sy))
            target=mt[cfg['target']][ids]
            memory=(model.memory_output(T(rc))-T(target)).square().mean()
            loss=point+memory;loss.backward()
            total_np,point_np,memory_np,grads=gm.composite(initial,rx,rc,ry,sx,sc,sy,target,cfg['detach_memory'])
            err=close([total_np,point_np,memory_np],[float(q.detach()) for q in [loss,point,memory]],1e-12,1e-10)
            objective_error=max(objective_error,err)
            assert set(grads)=={n for n,_ in model.named_parameters()}
            ge=0.
            for name,p in model.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(),name
                ge=max(ge,close(grads[name],p.grad,2e-12,1e-8))
            gradient_error=max(gradient_error,ge)
            close(grads['layers.0.weight'][:,20:26],np.zeros((64,6)),0,0)
            _,_,memory_grads=gm.memory_forward_gradient(rc,target,initial)
            for name in ['conv_a.weight','conv_a.bias','conv_b.weight','conv_b.bias']:
                close(grads[name],memory_grads[name],1e-12,1e-10)
            checks.append(dict(seed=seed,arm=arm,passed=True,real_memory_rows=len(ids),GAN_memory_rows=0,
                point_loss=point_np,memory_loss=memory_np,gradient_max_error=ge,first_step_encoder_memory_only_due_zero_fusion=True))
    for path,h in SOURCES.items():assert sha(path)==h,path
    result=dict(passed=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),new_model_fits=0,optimizer_steps=0,
        raw_source_numeric_reads=0,prepared_numeric_cap='2022-02-28',training_end='2021-02-21',gap_days=7,
        real_training_rows=2178,validation_rows=365,all_nine_seed_arm_first_batches_checked=True,
        original_data_scalers_context_GANpools_orders_preserved=True,initial_masked_function_exact=True,
        direct_PM_columns_have_zero_effect=True,real_only_memory_target_and_gradient_checked=True,
        nonzero_fusion_gradient_blocking_synthetic_check=synthetic,objective_max_error=objective_error,
        gradient_max_error=gradient_error,trainable_parameters=8978,cached_control_rows=len(cached),checks=checks,
        source_hashes=SOURCES)
    (OUT/'pretraining_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_hashes','checks','nonzero_fusion_gradient_blocking_synthetic_check']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
