"""Zero-fit input/label and independent phase-gradient preflight."""
from pathlib import Path
import json
import hashlib
import run_experiment
import numpy as np
import torch
from torch.nn import functional as F
from turn_phase_model_20261018 import TurnPhaseMLP
import turn_phase_math_20261018 as maths

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/turn_phase_shared_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    torch.set_num_threads(1)
    a=bank(OUT/'training_arrays.npz');lab=bank(OUT/'training_phase_labels.npz');c=bank(OUT/'train_context.npz')['pooled']
    assert a['dates'][-1]=='2021-02-21' and lab['valid'].sum()==2176
    back=a['y_raw'][1:-1]-a['y_raw'][:-2];ahead=a['y_raw'][2:]-a['y_raw'][1:-1]
    expected=np.select([(back>5)&(ahead>5),(back>5)&(ahead < -5),(back < -5)&(ahead < -5),(back < -5)&(ahead>5)], [0,1,2,3],4)
    np.testing.assert_array_equal(lab['labels'][1:-1],expected)
    assert lab['valid'][1:-1].all() and not lab['valid'][0] and not lab['valid'][-1]
    np.testing.assert_array_equal(lab['class_counts'],np.bincount(expected,minlength=5))
    np.testing.assert_array_equal(lab['class_weights'],1/np.sqrt(lab['class_counts']))
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv','train_context.npz','validation_context.npz']:
        assert sha(OUT/name)==sha(OLD/name),name
    checks=[]
    for seed in [42,2026,3407]:
        st=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        old=torch.load(OLD/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        for k in old:np.testing.assert_array_equal(st[k],old[k])
        assert set(st)==set(old)|{'phase_head.weight','phase_head.bias'}
        assert sha(OUT/f'shared/seed_{seed}/training_plan.npz')==sha(OLD/f'shared/seed_{seed}/training_plan.npz')
        for name in ['accepted.npz','context.npz']:
            assert sha(OUT/f'generation/seed_{seed}'/name)==sha(OLD/f'generation/seed_{seed}'/name)
        model=TurnPhaseMLP(float(st['y_min']),float(st['y_span']),float(st['y_mean']));model.load_state_dict(st)
        x=torch.from_numpy(a['X_normalized']);ctx=torch.from_numpy(c);y=torch.from_numpy(a['y_normalized'])
        pred,raw,logits,h=model.outputs(x,ctx)
        point=(pred-y).square().mean()
        ce=F.cross_entropy(logits[lab['valid']],torch.from_numpy(lab['labels'][lab['valid']]),weight=torch.from_numpy(lab['class_weights']))
        gp=torch.autograd.grad(point,h,retain_graph=True)[0];gc=torch.autograd.grad(ce,h,retain_graph=True)[0]
        cal=read(OUT/f'shared/seed_{seed}/phase_coefficient.json')
        np.testing.assert_allclose(cal['lambda_value'],.2*float(gp.norm())/float(gc.norm()),atol=1e-15,rtol=1e-14)
        # All original PM columns remain available with actual gradient flow.
        model.zero_grad(set_to_none=True);(point+cal['lambda_value']*ce).backward()
        assert model.layers[0].weight.grad[:,20:26].abs().max()>1e-8
        with torch.no_grad():
            alone=model.outputs(x[:1],ctx[:1]);mixed=model.outputs(torch.cat([x[:1],x[1:2]*100]),torch.cat([ctx[:1],ctx[1:2]*100]))
            for k in range(3):np.testing.assert_allclose(alone[k].numpy(),mixed[k][:1].numpy(),rtol=1e-12,atol=1e-10)
        checks.append(dict(seed=seed,lambda_value=cal['lambda_value'],original_PM_gradient_present=True))
    arithmetic=maths.self_check()
    assert arithmetic['passed']
    for p,h in read(OUT/'legacy_protection_hashes.json').items():assert sha(p)==h,p
    result=dict(passed=True,checks=checks,synthetic_arithmetic=arithmetic,new_fits=0,optimizer_steps=0,
      training_label_values_end='2021-02-21',future_inference_inputs=False,synthetic_phase_labels=0)
    (OUT/'pretraining_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
