"""Training-only descriptive check: contemporaneous proxy relations are not lag laws."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import forecast_daily_pipeline_20261022 as daily
import run_forecast_recency_sensitivity_20261024 as hourly

OUT=Path(__file__).resolve().parent/'diagnostics/physics_forecast_scope_20261025'

def main():
    OUT.mkdir(exist_ok=False)
    dates,pm,target=hourly.load();f,times=daily.load()
    cal=pd.read_csv(hourly.OUT/'calendar_manifest.csv')
    y=target.PM25_archived_mean.to_numpy()
    complete=np.array([len(pm[i*24+1:i*24+25,0])==24 and np.isfinite(pm[i*24+1:i*24+25,0]).all() for i in range(len(dates))])
    rows=[]
    for name,cut,start,stop in daily.FOLDS:
        ok=(cal.paired_evaluable.to_numpy()&complete&(dates<=cut)&(times<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        months=pd.to_datetime(dates).month
        for var,expected in [('DI',-1),('RI_proxy',1)]:
            for lag in [0,2]:
                v=f[var].shift(lag).to_numpy()
                for season,monthset in [('all',list(range(1,13))),('winter',[12,1,2]),('spring',[3,4,5]),('summer',[6,7,8]),('autumn',[9,10,11])]:
                    ids=np.flatnonzero(ok&np.isfinite(v)&np.isin(months,monthset))
                    a,b=y[ids],v[ids]
                    pear=float(np.corrcoef(a,b)[0,1])
                    spear=float(pd.Series(a).corr(pd.Series(b),method='spearman'))
                    rows.append(dict(fold=name,training_cutoff=cut,variable=var,lag_days=lag,season=season,n=len(ids),
                        pearson=pear,spearman=spear,expected_sign=expected,pearson_matches_direction=bool(pear*expected>=0),
                        meaning='contemporaneous training-output relationship' if lag==0 else 'historical input versus future target; not the patent contemporaneous constraint'))
    pd.DataFrame(rows).to_csv(OUT/'training_only_correlations.csv',index=False,encoding='utf-8-sig')
    evidence=pd.DataFrame(rows)
    print(evidence[evidence.season=='all'][['fold','variable','lag_days','n','pearson','spearman']].round(4).to_string(index=False))
    notes='''# 物化约束在预测任务中的位置

此诊断只读取各折训练截止之前的数值，未使用验证结果选择约束方向或权重。相关系数为描述统计，不是因果估计，不证明或否定扩散/化学机制。

DI=日BLH×日风速、RI=日NO₂+MDA8均为代理。旧生成器惩罚同一生成日PM与DI的正协方差、PM与RI的负协方差。直接把历史DI/RI与未来PM强行约束为相同方向，已经改变了关系的时间尺度，不是原约束的等价搬运。

本轮ENV特征对照加入预测发布前可得的DI/RI等历史信息，仅检验信息贡献，不称为已施加软约束，也不能归因于GAN。小时DI缺少同频BLH支撑，不能把一个日DI复制24遍当成观测到的小时扩散状态。

以后若对未来小时过程扩充，应同时生成与其日均对应的未来环境状态，在训练期对PM小时预测的固定日均与同日生成DI/RI施加软约束，并单列关掉软约束的对照。未来环境只能是生成器输出或训练监督，不能使用目标当天实测环境作预测输入。还需检验是否只改变同一X的标签均值，以及真实增加了哪些历史输入情景。

旧GAN库使用日尺度历史条件，不能当作已适配本轮3小时截止输入；在没有重新训练和验收前不调用。保留其源码、权重、约束和失败结果，使后续对接可追溯。当前不宣称完整专利流程已经验证成功。

NO₂日均与MDA8统计口径不同，RI不能称为守恒量。原天气上游CTGAN拟合范围、日窗口及实际发布时延未核实，包含DI的路线仍属探索性。
'''
    (OUT/'约束适用范围.md').write_text(notes,encoding='utf-8')
    (OUT/'receipt.json').write_text(json.dumps(dict(training_only=True,numeric_cap=daily.CAP,no_models_fitted=True,
        no_constraint_or_model_selection_from_diagnostic=True,correlation_rows=len(rows),target_day_environment_used_as_predictor=False),indent=2),encoding='utf-8')

if __name__=='__main__':main()
