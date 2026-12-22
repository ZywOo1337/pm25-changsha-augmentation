"""Zero-fit residual summaries and synthetic derivative/decision checks.

Only the capped, already audited shared training feature bank is read.
No model, runner, optimizer or post-cap observation is loaded.
"""
from pathlib import Path
import json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'diagnostics/mechanism_design_20261019'
FOLDS=[('2018','2018-03-01'),('2019','2019-03-01'),('2020','2020-03-01')]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    assert not p.exists(),p
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    p=ROOT/'outputs/shared_spatial_pilot_20261019/training_features.npz'
    with np.load(p,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    assert a['X'].shape==(2178,3,59) and a['dates'][0]=='2015-03-08' and a['dates'][-1]=='2021-02-21'
    rows=[]
    for fold,start in FOLDS:
        ti=np.flatnonzero(a['dates'].astype('datetime64[D]')<=np.datetime64(start)-np.timedelta64(8,'D'))
        for j,city in enumerate(['CS','XT','ZZ']):
            y=a['y'][ti,j];b=a['base'][ti,j];valid=y>=0;y=y[valid];b=b[valid];r=y-b
            q=np.quantile(r,[.05,.5,.95]);tail=r>q[2]
            rows.append(dict(fold=fold,city=city,n=len(y),n_positive_residual=int((r>0).sum()),
                positive_fraction=float((r>0).mean()),n_high_y=int((y>75).sum()),
                n_high_y_positive_r=int(((y>75)&(r>0)).sum()),n_clean_y_positive_r=int(((y<=75)&(r>0)).sum()),
                n_high_y_nonpositive_r=int(((y>75)&(r<=0)).sum()),residual_q05_median_q95=q.tolist(),
                n_top5pct_residual=int(tail.sum()),n_top5pct_residual_clean_y=int((tail&(y<=75)).sum())))
    # Synthetic only; finite differences differentiate the literal loss.
    t=np.array([-12.,-2.,4.,25.]);mass=np.array([.4,.3,.2,.1]);s2=49.
    finite=[]
    for h2 in [0.,49.]:
        v=s2+h2
        for f,r in [(-5.,-2.),(3.,25.),(30.,4.)]:
            def loss(x):
                score=np.log(mass)-.5*(x-t)**2/v;m=score.max()
                return .5*(x-r)**2+s2*(m+np.log(np.exp(score-m).sum()))
            score=np.log(mass)-.5*(f-t)**2/v;prob=np.exp(score-score.max());prob/=prob.sum()
            mean=prob@t;variance=prob@((t-mean)**2)
            gradient=h2/v*f+s2/v*mean-r;hessian=h2/v+s2/v**2*variance
            step=1e-3
            dg=(loss(f+step)-loss(f-step))/(2*step)
            dh=(loss(f+step)-2*loss(f)+loss(f-step))/step**2
            assert abs(dg-gradient)<1e-6 and abs(dh-hessian)<1e-6
            assert hessian>=h2/v
            finite.append(dict(sigma_squared=s2,bandwidth_squared=h2,pred=f,target=r,
                gradient_error=abs(dg-gradient),hessian_error=abs(dh-hessian),hessian=hessian))
    # Same observed X, two possible local departures: high-value bias can
    # coexist with the exact conditional expectation, without a code bug.
    prob=np.array([.1,.9]);residual=np.array([50.,-10.]);mean=float(prob@residual)
    risk=float(prob@((mean-residual)**2));always_positive_risk=float(prob@((50.-residual)**2))
    assert mean==-4. and risk==324. and always_positive_risk==3240.
    state=dict(verified=True,actual_data_model_fits=0,synthetic_optimizers=0,maximum_numeric_date='2021-02-21',
        old_validation_read=False,original_workbooks_opened=0,sources={str(p):sha(p),str(Path(__file__)):sha(__file__)},
        training_residual_summaries=rows,synthetic_finite_difference_checks=finite,
        identifiability_counterexample=dict(base=70.,two_possible_y=[120.,60.],probabilities=prob.tolist(),
            conditional_expected_residual=mean,conditional_expected_y=66.,optimal_MSE=risk,
            predict_always_120_MSE=always_positive_risk))
    DEST.mkdir(parents=True,exist_ok=True);write(DEST/'math_training_residual_summary.json',state)
    print(json.dumps({k:v for k,v in state.items() if k not in ['training_residual_summaries','synthetic_finite_difference_checks']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
