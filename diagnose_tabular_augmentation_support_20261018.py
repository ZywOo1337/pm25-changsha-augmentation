"""Training-only descriptive augmentation support; no models or selection."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/tabular_signal_20261018'


def main():
    assert not (OUT/'training_augmentation_support.csv').exists()
    with np.load(OUT/'training_arrays.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    assert max(a['dates'])=='2021-02-21'
    records=[]
    for seed in [42,2026,3407]:
        with np.load(OUT/f'generation/seed_{seed}/accepted.npz',allow_pickle=False) as z:g={k:z[k].copy() for k in z.files}
        assert np.max(g['source_positions'])<len(a['dates'])
        for source,y,lag,weight in [('real',a['y_raw'],a['X_raw'][:,20],1.),('GAN',g['y_raw'],g['X_raw'][:,20],.1)]:
            high=y>75;steep=high&((y-lag)>20)
            records.append(dict(seed=seed,source=source,rows=len(y),per_row_weight=weight,weighted_mass=len(y)*weight,
                high_rows=int(high.sum()),high_weighted_mass=float(high.sum()*weight),gt115=int((y>115).sum()),
                gt150=int((y>150).sum()),steep_high_rise_rows=int(steep.sum()),steep_high_rise_weighted_mass=float(steep.sum()*weight),
                minimum_y=float(y.min()),maximum_y=float(y.max()),maximum_change=float((y-lag).max())))
    pd.DataFrame(records).to_csv(OUT/'training_augmentation_support.csv',index=False)
    receipt=dict(new_model_fits=0,optimizer_steps=0,maximum_numeric_source_date='2021-02-21',
        raw_later_rows_loaded=False,diagnostic_only=True,no_new_rejection_or_sample_weight_change=True,
        weighted_mass_is_not_independent_sample_count=True,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'training_augmentation_support_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(records).to_string(index=False))


if __name__=='__main__':main()
