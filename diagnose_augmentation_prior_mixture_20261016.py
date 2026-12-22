"""Training-only law-of-total-covariance check under fixed class quotas."""
from pathlib import Path
import hashlib
import json
import run_experiment as ex
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'outputs/capped_recon2_physics_20261013'
OUT=ROOT/'outputs/augmentation_mechanism_20261016'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert (OUT/'run_complete.json').is_file()
    source=ROOT/'data/supplied_data.csv'
    hashes={str(source):sha(source)}
    rows=[]
    for fold in ('main','historical_2020','historical_2021'):
        folder=OLD/f'fold_{fold}'
        files=[folder/'fold_preprocessing.json',folder/'quota_capped_inverse.json',folder/'eligible_training_clusters.csv']
        hashes.update({str(p):sha(p) for p in files})
        prep=json.loads(files[0].read_text(encoding='utf-8'))
        quotas=np.array(json.loads(files[1].read_text(encoding='utf-8'))['quotas'],dtype=int)
        assignments=pd.read_csv(files[2])
        raw=pd.read_csv(source,nrows=prep['n_train'],float_precision='round_trip')
        dates=pd.to_datetime(raw.Date.astype(str),format='%Y%m%d')
        assert str(dates.iloc[-1].date())==prep['train_end']
        frame=ex.engineer(raw).iloc[assignments.endpoint_id.to_numpy(int)].copy()
        labels=assignments.cluster.to_numpy(int)
        counts=np.bincount(labels,minlength=len(quotas))
        assert counts.sum()==len(frame) and (counts>0).all()
        y=frame.PM25.to_numpy(float)
        for variable,desired in [('DI','nonpositive'),('RI_proxy','nonnegative')]:
            v=frame[variable].to_numpy(float)
            natural_scale=float(y.std()*v.std())
            for scheme,class_mass in [('natural',counts/counts.sum()),('quota',quotas/quotas.sum())]:
                w=class_mass[labels]/counts[labels]
                assert abs(w.sum()-1)<1e-12
                my,mv=float(w@y),float(w@v)
                covariance=float(w@((y-my)*(v-mv)))
                sy=float(np.sqrt(w@((y-my)**2)))
                sv=float(np.sqrt(w@((v-mv)**2)))
                within,between=0.,0.
                for c,mass in enumerate(class_mass):
                    yc,vc=y[labels==c],v[labels==c]
                    within+=float(mass*np.mean((yc-yc.mean())*(vc-vc.mean())))
                    between+=float(mass*(yc.mean()-my)*(vc.mean()-mv))
                assert np.isclose(covariance,within+between,rtol=1e-12,atol=1e-9)
                corr=covariance/(sy*sv)
                rows.append(dict(fold=fold,variable=variable,scheme=scheme,n_real=len(y),
                    desired_sign=desired,covariance=covariance,within_class_covariance=within,
                    between_class_mean_covariance=between,correlation=corr,
                    covariance_normalized_to_natural_std=covariance/natural_scale,
                    within_normalized_to_natural_std=within/natural_scale,
                    between_normalized_to_natural_std=between/natural_scale,
                    sign_passed=bool(corr<=0 if variable=='DI' else corr>=0),
                    weights='class mass divided by eligible class count',
                    decomposition_residual=covariance-within-between))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'training_prior_mixture_decomposition.csv',index=False)
    for p,digest in hashes.items():
        assert sha(p)==digest
    ri=table.loc[table.variable.eq('RI_proxy')]
    lines=['# 训练内类别配额与全局代理先验','',
        '0次拟合，仅使用各期真实训练前缀和冻结AP类别/配额。quota分布表示在每类仍按其真实经验分布抽样时，固定增强配额对应的期望混合分布；不是某一次有限bootstrap，也不是新观测。','',
        '|时期|自然真实分布 corr(PM,RI)|配额重加权真实分布 corr(PM,RI)|',
        '|---|---:|---:|']
    for fold in ('main','historical_2020','historical_2021'):
        r=ri.loc[ri.fold.eq(fold)].set_index('scheme')
        lines.append(f"|{fold}|{r.loc['natural','correlation']:.6f}|{r.loc['quota','correlation']:.6f}|")
    lines += ['',
        '协方差按总体协方差＝类内平均协方差＋类均值之间协方差独立重算。CSV保存原单位与以自然真实标准差归一的三项；归一项不是可任意相加的Pearson相关系数。',
        '',
        '即使每类条件分布不变，仅改变类别比例也可能改变总体相关方向。若配额重加权的真实样本混合已不满足全局RI正向先验，就不能把生成批次不满足该先验直接等同于化学不合理；也不能只凭通过先验认定增强有效。它说明当前的混合分布、总体相关规则与类条件保持需要分开检验，不证明每个约束都错误，也不证明所有可生成集合不可行。',
        '',
        '这些结果只诊断当前经验代理约束。尚未定义有可辨识源汇的化学守恒，也不据此自动放宽阈值、反转先验或修改已经运行的算法。']
    (OUT/'训练配额与全局先验.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    receipt=dict(completed=True,new_fits=0,rows=len(table),sources_sha256=hashes,
        scope='real training prefixes; no validation outcomes used for diagnosis computation',
        max_decomposition_residual=float(table.decomposition_residual.abs().max()))
    (OUT/'training_prior_mixture_audit.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(table[['fold','variable','scheme','correlation','sign_passed']].to_string(index=False))


if __name__=='__main__':
    main()
