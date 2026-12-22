"""CPU paired noise response for saved reconstruction/checkpoint arms."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import gan_checkpoint_control as control
import full_environment_gan as joint
import run_experiment as ex
import optimize_experiment as opt
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/"gan_checkpoint_reconstruction_20261013")
    args=parser.parse_args();out=args.output.resolve()
    if not (out/"checkpoint_reconstruction_complete.json").exists():
        raise RuntimeError("Finish GAN training first.")
    torch.set_num_threads(4)
    source=pd.read_csv(ROOT/"data"/"supplied_data.csv",float_precision="round_trip")
    source["date"]=pd.to_datetime(source.Date.astype(str),format="%Y%m%d")
    quality=pd.read_csv(out/"accepted_quality.csv")
    rows,cache=[],{}
    for r in quality.to_dict("records"):
        if r["policy"]!="patent_inverse" or not r["selected_checkpoint_available"]:
            continue
        key=(r["fold"],int(r["seed"]))
        if key not in cache:
            folder=out/f"fold_{r['fold']}";p=opt.read_json(folder/"fold_preprocessing.json")
            train=ex.engineer(source[source.date<=pd.Timestamp(p["train_end"])].reset_index(drop=True))
            inventory=pd.read_csv(folder/"eligible_training_clusters.csv")
            labels=inventory.cluster.to_numpy(int);ids=inventory.endpoint_id.to_numpy(int)
            q=np.array(opt.read_json(folder/"quota_patent_inverse.json")["quotas"])
            weights=ex.generator_sampling_weights(labels,q);weights=weights/weights.sum()
            random=np.random.default_rng(int(r["seed"])+9601)
            chosen=random.choice(len(ids),size=32,replace=True,p=weights)
            values=((train[joint.FULL_NAMES].to_numpy()-np.array(p["full_minimum"]))/np.array(p["full_span"])).astype(np.float32)
            contexts=np.stack([values[t-7:t,:len(joint.PRIMITIVES)] for t in ids[chosen]])
            context=torch.tensor(np.repeat(contexts,16,axis=0))
            regime=torch.tensor(np.repeat(labels[chosen],16),dtype=torch.long)
            generator=torch.Generator().manual_seed(int(r["seed"])+19601)
            noise=torch.randn(32*16,8,generator=generator)
            mapping=joint.FullEnvironmentalMap(p["full_minimum"],p["full_span"],p["maximum"])
            cache[key]=(context,regime,noise,mapping,train.PM25.iloc[ids].std(ddof=0))
        context,regime,noise,mapping,real_std=cache[key]
        folder=out/f"fold_{r['fold']}"/f"seed_{int(r['seed'])}"/r["policy"]/f"recon_{r['reconstruction_weight']:g}"
        g,_=control.load_checkpoint(folder/"checkpoints"/f"epoch_{int(r['checkpoint_epoch']):03d}.pt",SimpleNamespace(device=torch.device("cpu")))
        with torch.no_grad():
            _,raw=mapping(g(context,noise,regime))
        pm=raw[:,0].numpy().astype(float).reshape(32,16)
        standard_deviation=pm.std(axis=1)
        rows.append(dict(fold=r["fold"],seed=int(r["seed"]),reconstruction_weight=r["reconstruction_weight"],
            checkpoint_strategy=r["checkpoint_strategy"],checkpoint_epoch=int(r["checkpoint_epoch"]),
            pm_noise_std_mean=float(standard_deviation.mean()),pm_noise_std_median=float(np.median(standard_deviation)),
            relative_to_train_pm_std=float(standard_deviation.mean()/real_std)))
    table=pd.DataFrame(rows)
    destination=out/"paired_noise_sensitivity.csv"
    if destination.exists():
        previous=pd.read_csv(destination,float_precision="round_trip")
        np.testing.assert_allclose(previous.pm_noise_std_mean,table.pm_noise_std_mean,rtol=0,atol=1e-10)
    table.to_csv(destination,index=False)
    ex.dump_json(out/"paired_noise_audit.json",dict(completed=True,checkpoint_arms=len(table),
        training_histories_per_arm=32,noise_replicates=16,shared_inputs_for_all_R_and_strategies=True,
        cpu_only=True,model_fitting=False,no_validation_or_test_labels=True,
        interpretation="Noise response magnitude alone does not prove realistic diversity or mode collapse."))
    print(f"Paired noise response saved for {len(table)} checkpoint arms.",flush=True)


if __name__=="__main__":
    main()
