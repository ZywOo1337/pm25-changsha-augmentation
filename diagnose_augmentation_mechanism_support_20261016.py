"""Training-only context support audit; no model fitting or later numeric data."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/augmentation_mechanism_20261016'
SOURCE=ROOT/'data/supplied_data.csv'
OLD=ROOT/'outputs/capped_recon2_physics_20261013'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert (OUT/'run_complete.json').is_file()
    fits=pd.read_csv(OUT/'model_fit_counts.csv')
    metrics=pd.read_csv(OUT/'validation_metrics.csv')
    rows=[]
    hashes={str(SOURCE):sha(SOURCE)}
    for fold in ('main','historical_2020','historical_2021'):
        path=OLD/f'fold_{fold}/fold_preprocessing.json'
        hashes[str(path)]=sha(path)
        prep=json.loads(path.read_text(encoding='utf-8'))
        data=pd.read_csv(SOURCE,nrows=prep['n_train'],float_precision='round_trip')
        dates=pd.to_datetime(data.Date.astype(str),format='%Y%m%d')
        assert str(dates.iloc[-1].date())==prep['train_end']
        lag=data.PM25.shift(1).to_numpy(float)
        for rec in fits.loc[fits.fold.eq(fold)].itertuples(index=False):
            folder=Path(rec.folder)
            npz=folder/'fit_arrays.npz'
            audit=json.loads((folder/'fit_audit.json').read_text(encoding='utf-8'))
            hashes[str(npz)]=sha(npz)
            with np.load(npz,allow_pickle=False) as z:
                y=z['y'].copy();w=z['weights'].copy();ids=z['real_endpoint_ids'].copy()
            nr=audit['n_real']
            for scope in ('real','augmented'):
                if scope=='real':
                    target=y[:nr];weights=w[:nr];context=ids
                elif audit['n_generated']:
                    extra_path=folder/'generated_training.csv'
                    hashes[str(extra_path)]=sha(extra_path)
                    extra=pd.read_csv(extra_path,float_precision='round_trip')
                    context=extra.context_id.to_numpy(int)
                    target=y[nr:];weights=w[nr:]
                    assert len(context)==len(target)
                else:
                    continue
                assert context.min()>=7 and context.max()<len(data)
                actual_lag=lag[context]
                delta=target-actual_lag
                masks={'high':target>75,'gt115':target>115,'gt150':target>150,
                    'delta_gt100':delta>100,'lag_gt75':actual_lag>75,
                    'lag_gt75_delta_gt100':(actual_lag>75)&(delta>100)}
                row=dict(fold=fold,seed=int(rec.seed),arm=rec.arm,scope=scope,n=len(target),
                    total_weight=float(weights.sum()),unique_context_ids=int(len(np.unique(context))),
                    pm_mean=float(target.mean()),pm_max=float(target.max()),
                    largest_context_lag=float(actual_lag.max()),largest_delta=float(delta.max()))
                for name,mask in masks.items():
                    row['n_'+name]=int(mask.sum())
                    row['weight_'+name]=float(weights[mask].sum())
                    row['unique_contexts_'+name]=int(len(np.unique(context[mask])))
                rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'training_context_support.csv',index=False)
    for p,digest in hashes.items():
        assert sha(p)==digest
    receipt=dict(completed=True,new_fits=0,max_local_numeric_read='training prefixes only, latest 2022-02-28',
        rows=len(table),sources_sha256=hashes,
        note='Generated lag and delta describe conditioning on real history, not independent observed events or predictors in this 20-feature experiment.')
    (OUT/'training_context_support_audit.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(table[['fold','seed','arm','scope','n','n_delta_gt100','n_lag_gt75_delta_gt100','unique_contexts_lag_gt75_delta_gt100']].to_string(index=False))


if __name__=='__main__':
    main()
