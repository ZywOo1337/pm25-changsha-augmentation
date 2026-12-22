"""Zero-fit scalar-loss diagnosis using frozen training reference statistics.

Ratios compare the derivative with respect to the same normalized prediction
at the same residual. They do not compare learned network parameter gradients
or prove a causal explanation for differences between selected checkpoints.
"""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'outputs/positive_temporal_20261017'
OUT=ROOT/'diagnostics/method_review_20261017/gradient_scale'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[];hashes={}
    for fold in ('main','historical_2020','historical_2021'):
        for stage in ('inner','outer'):
            path=SOURCE/f'fold_{fold}/{stage}/training_reference.json'
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            ref=json.loads(path.read_text(encoding='utf-8'))['reference']
            span=ref['y_span']
            for magnitude in (1.,5.,10.,20.,50.):
                e=magnitude/span
                # expm1(-e), e<0: |dL/dprediction_norm|=exp(|e|).
                # expm1(e/2), e>0: |dL/dprediction_norm|=exp(e/2)/2.
                # Squared normalized error: |dL/dprediction_norm|=2|e|.
                mse=2*e;under=math.exp(e);over=math.exp(e/2)/2
                rows.append(dict(fold=fold,stage=stage,gamma_raw=ref['gamma_raw'],
                    y_span=span,absolute_raw_error=magnitude,absolute_normalized_error=e,
                    MSE_absolute_prediction_gradient=mse,
                    extreme_under_EPL_absolute_prediction_gradient=under,
                    extreme_over_EPL_absolute_prediction_gradient=over,
                    under_EPL_to_MSE_gradient_ratio=under/mse,
                    over_EPL_to_MSE_gradient_ratio=over/mse))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'scalar_gradient_ratios.csv',index=False,encoding='utf-8-sig')
    ten=table.loc[table.fold.eq('main')&table.stage.eq('outer')&table.absolute_raw_error.eq(10.)].iloc[0]
    assert abs(ten.under_EPL_to_MSE_gradient_ratio-13.649499026756223)<1e-12
    receipt=dict(verified=True,new_model_fits=0,new_GAN_fits=0,source_data_rows_read=0,
        frozen_training_reference_files_read=len(hashes),source_sha256=hashes,
        derivative_variable='normalized prediction; raw prediction ratios are identical by the common1/span chain factor',
        same_prediction_link_and_same_residual_required_for_the_ratio=True,
        at_exact_extreme_zero_residual=dict(loss=0,left_derivative=-1,right_derivative=.5,
            selected_implementation_derivative=.5,subgradient_includes_zero=True),
        ordinary_MSE_zero_residual_gradient=0,
        caveat='Not a comparison of learned parameter gradients, not proof of overfitting, not a guarantee that joint performance is impossible',
        paper='https://www.ijcai.org/proceedings/2024/0568.pdf',
        scope='local frozen loss-only normalized adaptation, not full EWT/attention/LSTM reproduction',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'audit.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(verified=True,new_fits=0,main_error10_under_ratio=ten.under_EPL_to_MSE_gradient_ratio,
        main_error10_over_ratio=ten.over_EPL_to_MSE_gradient_ratio),ensure_ascii=False))


if __name__=='__main__':main()
