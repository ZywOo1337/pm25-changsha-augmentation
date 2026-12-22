"""Independent numerical comparison of delivered figure CSVs against source audit."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent/'outputs'
AUDIT=BASE/'clean_figures_20261014'/'data_audit'
DELIVERY=Path(r'E:\2026论文2\实验结果图_20261014\数据')
source=pd.read_csv(AUDIT/'prediction_summary.csv')
fidelity=pd.read_csv(AUDIT/'fidelity_summary.csv')
incumbent=pd.read_csv(AUDIT/'incumbent_context.csv')
qualification=pd.read_csv(AUDIT/'qualification_summary.csv')
checks=[]

def number_check(actual, expected, tag, tol=1e-10):
    a=np.asarray(actual,dtype=float);e=np.asarray(expected,dtype=float)
    assert a.shape==e.shape,tag
    assert np.array_equal(np.isnan(a),np.isnan(e)),tag
    error=float(np.max(np.abs(a-e))) if a.size else 0.0
    assert error < tol,(tag,error)
    return error

def record(path, rows, errors):
    checks.append({'figure_data_file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows_checked':rows,'maximum_numeric_difference':max(errors or [0.0]),'passed':True})

f1=DELIVERY/'01_预测误差_data.csv'
d=pd.read_csv(f1)
assert len(d)==126
errors=[]
for _,r in d.iterrows():
    e=source[(source.fold==r.fold)&(source.kind==r.kind)&(source.profile==r.profile)].iloc[0]
    for actualcol,expectedcol in [('mean',r.metric+'_mean'),('change_pct',r.metric+'_change_pct'),('standard_deviation',r.metric+'_std'),('seed_count','seed_count')]:
        errors.append(number_check([r[actualcol]],[e[expectedcol]],f'Fig01 {r.fold}/{r.kind}/{r.profile}/{actualcol}'))
record(f1,len(d),errors)

f2=DELIVERY/'02_SVR污染日误差_data.csv'
d=pd.read_csv(f2);assert len(d)==24
errors=[]
for _,r in d.iterrows():
    if r.profile=='incumbent':
        e=incumbent[(incumbent.fold==r.fold)&(incumbent.kind=='svr')].iloc[0]
        assert r.checkpoint_strategy=='training_selected' and r.quota_policy=='patent_inverse'
    else:
        e=source[(source.fold==r.fold)&(source.kind=='svr')&(source.profile==r.profile)].iloc[0]
        assert r.checkpoint_strategy=='final'
    for c in ['rmse_pollution_mean','rmse_pollution_std','seed_count']:
        errors.append(number_check([r[c]],[e[c]],f'Fig02 {r.fold}/{r.profile}/{c}'))
record(f2,len(d),errors)

for filename,fields in [('03_稀疏类别化学偏移_data.csv',{'quota_weighted_absolute_class_mean_shift_mean':'absolute_class_mean_shift_mean','quota_weighted_absolute_class_mean_shift_std':'absolute_class_mean_shift_std','quota_weighted_absolute_class_mean_shift_count':'seed_count'}),
                        ('04_类内分布宽度_data.csv',{'within_std_ratio_mean':'within_std_ratio_mean','within_std_ratio_std':'within_std_ratio_std','within_std_ratio_count':'seed_count'})]:
    path=DELIVERY/filename;d=pd.read_csv(path);errors=[]
    assert len(d)==(27 if filename.startswith('03') else 9)
    for _,r in d.iterrows():
        assert r.checkpoint_strategy=='final'
        e=fidelity[(fidelity.fold==r.fold)&(fidelity.profile==r.profile)&(fidelity.bucket==r.bucket)&(fidelity.field==r.field)].iloc[0]
        for a,b in fields.items():
            errors.append(number_check([r[a]],[e[b]],f'{filename} {r.fold}/{r.profile}/{r.field}/{a}'))
    record(path,len(d),errors)

f5=DELIVERY/'05_约束通过数_data.csv'
d=pd.read_csv(f5);assert len(d)==4
errors=[]
for _,r in d.iterrows():
    e=qualification[qualification.profile==r.profile].iloc[0]
    for c in d.columns[1:]:
        errors.append(number_check([r[c]],[e[c]],f'Fig05 {r.profile}/{c}'))
record(f5,len(d),errors)

f6=DELIVERY/'06_筛选阈值与聚类_data.csv'
d=pd.read_csv(f6)
t=pd.read_csv(BASE/'correlation_threshold_sensitivity_20261014'/'threshold_sensitivity_summary.csv')
assert len(d)==len(t)==9
t=t.set_index(['fold','correlation_threshold']).loc[d.set_index(['fold','correlation_threshold']).index].reset_index()
errors=[]
for c in d.columns:
    if pd.api.types.is_numeric_dtype(d[c]):
        errors.append(number_check(d[c],t[c],'Fig06 '+c))
    else:
        assert d[c].fillna('NULL').tolist()==t[c].fillna('NULL').tolist(),c
record(f6,len(d),errors)

result={'passed':True,'figure_count':6,'total_rows_checked':sum(c['rows_checked'] for c in checks),'maximum_numeric_difference':max(c['maximum_numeric_difference'] for c in checks),'training_runs':0,'new_scores_computed':0,'checks':checks,'notes':['Figures 1, 3, 4, 5 compare fixed epoch100 results.','The old inverse-quota R2 candidate in Figure 2 retains training-selected status and distinct quota label.','Figure 6 contains training-only threshold sensitivity, including 0.25; this is not a prediction trial at 0.25.','Natural reference threshold is not applicable to old .30 or .20 arms; applicable_count=0 is retained.']}
(AUDIT/'delivered_figure_numeric_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False,indent=2))
