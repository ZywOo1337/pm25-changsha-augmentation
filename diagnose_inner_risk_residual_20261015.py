"""Read saved chronological inner MSE predictions; analytical calibration diagnostic only.

No fitted predictor, classifier, external validation read, or deployment rule is created.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
QOUT = ROOT / 'outputs/quantile_tail_optimization_20261014'
ASOUT = ROOT / 'outputs/asymmetric_tail_optimization_20261014'
OUT = ROOT / 'outputs/risk_residual_diagnostics_20261015'
FOLD_YEARS = {'main': (2020, 2021), 'historical_2020': (2018, 2019),
              'historical_2021': (2019, 2020)}
FOLD_SPEC = {'main': 'gate_flat_8_p1', 'historical_2020': 'blend_flat_8_a0.5',
             'historical_2021': 'gate_flat_8_p1'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metric(y, p):
    e = np.asarray(p) - np.asarray(y)
    result = {}
    for tag, mask in [('all', np.ones(len(e), bool)), ('clean', y <= 75),
                      ('high', y > 75), ('gt115', y > 115), ('gt150', y > 150)]:
        v = e[mask]
        result.update({f'n_{tag}': len(v), f'rmse_{tag}': np.sqrt(np.mean(v*v)) if len(v) else np.nan,
                       f'bias_{tag}': np.mean(v) if len(v) else np.nan})
    return result


def analytical_b(y, p, g, weight_factor):
    w = np.where(y > 75, weight_factor, 1.)
    return float(np.sum(w*g*(y-p))/np.sum(w*g*g))


def assess(y, p, g, b):
    old, new = metric(y, p), metric(y, p+b*g)
    result = {f'original_{k}': v for k, v in old.items()}
    result.update({f'corrected_{k}': v for k, v in new.items()})
    for tag in ('all', 'clean', 'high', 'gt115', 'gt150'):
        result[f'rmse_{tag}_change_pct'] = (new[f'rmse_{tag}']/old[f'rmse_{tag}']-1.)*100
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {str(Path(__file__).resolve()): sha(__file__)}
    frames = {}
    rows, correlations, groups, transfers, pooled_rows = [], [], [], [], []
    for path in sorted((QOUT/'inner').glob('year_*/*/squared_error/predictions.csv')):
        year, spec = int(path.parents[2].name[5:]), path.parents[1].name
        hashes[str(path)] = sha(path)
        frame = pd.read_csv(path, float_precision='round_trip')
        peer = ASOUT/'inner'/f'year_{year}'/spec/'squared_error/predictions.csv'
        hashes[str(peer)] = sha(peer)
        pd.testing.assert_frame_equal(frame, pd.read_csv(peer, float_precision='round_trip'), check_exact=True)
        dates = pd.to_datetime(frame.date)
        assert dates.min() == pd.Timestamp(f'{year}-03-01')
        assert dates.max() == pd.Timestamp(f'{year+1}-02-28') or dates.max() == pd.Timestamp(f'{year+1}-02-29')
        y, p, tail, prob = (frame[c].to_numpy(float) for c in
                           ('observed_pm25', 'predicted_pm25', 'tail_prediction', 'gate_probability'))
        residual = y-p
        candidates = {'tail_sigmoid_75_15': 1/(1+np.exp(-(tail-75)/15))}
        if spec.startswith('gate_'):
            candidates['saved_gate_probability'] = prob
        else:
            assert (prob == 0).all()  # placeholder; no classifier is represented here.
        frames[(year, spec)] = (frame, candidates)
        for name, g in candidates.items():
            for factor in (1., 8.):
                b = analytical_b(y, p, g, factor)
                rows.append(dict(year=year, spec_id=spec, risk=name, high_target_weight=factor,
                                 analytical_b=b, b_constrained_nonnegative=max(0., b),
                                 diagnostic_only_in_sample_coefficient=True, **assess(y, p, g, b)))
            for tag, mask in [('all', np.ones(len(y), bool)), ('clean', y <= 75), ('high', y > 75), ('gt150', y > 150)]:
                r, v = residual[mask], g[mask]
                correlations.append(dict(year=year, spec_id=spec, risk=name, observation_group=tag,
                    n=int(mask.sum()), risk_mean=float(v.mean()) if len(v) else np.nan,
                    residual_mean=float(r.mean()) if len(r) else np.nan,
                    risk_residual_correlation=float(np.corrcoef(v, r)[0,1]) if len(v)>1 and np.std(v)>0 and np.std(r)>0 else np.nan,
                    tail_mean=float(tail[mask].mean()) if mask.any() else np.nan))
            for variable, values, cuts in [('risk', g, [0,.1,.25,.5,.75,1.000001]),
                                           ('tail_prediction', tail, [-np.inf,35,75,115,150,np.inf])]:
                bins = pd.cut(values, cuts, include_lowest=True)
                for binlabel in bins.categories:
                    mask = bins == binlabel
                    if not mask.any():
                        continue
                    groups.append(dict(year=year, spec_id=spec, risk=name, group_variable=variable,
                        group=str(binlabel), n=int(mask.sum()), observed_high_n=int(((y>75)&mask).sum()),
                        observed_high_fraction=float((y[mask]>75).mean()), risk_mean=float(g[mask].mean()),
                        residual_mean=float(residual[mask].mean()), residual_sd=float(residual[mask].std(ddof=1)) if mask.sum()>1 else np.nan,
                        observed_mean=float(y[mask].mean()), predicted_mean=float(p[mask].mean()), tail_mean=float(tail[mask].mean())))
    for fold, (early, late) in FOLD_YEARS.items():
        spec = FOLD_SPEC[fold]
        earlier, risks_early = frames[(early, spec)]
        later, risks_late = frames[(late, spec)]
        ey, ep = (earlier[c].to_numpy(float) for c in ('observed_pm25','predicted_pm25'))
        ly, lp = (later[c].to_numpy(float) for c in ('observed_pm25','predicted_pm25'))
        for risk, eg in risks_early.items():
            for factor in (1., 8.):
                b = analytical_b(ey, ep, eg, factor)
                transfers.append(dict(fold=fold, spec_id=spec, coefficient_source_year=early,
                    forward_evaluation_year=late, risk=risk, high_target_weight=factor, analytical_b=b,
                    forward_only=True, diagnostic_not_adoption=True,
                    **assess(ly, lp, risks_late[risk], b)))
                pooled_y, pooled_p = np.concatenate([ey,ly]), np.concatenate([ep,lp])
                pooled_g = np.concatenate([eg,risks_late[risk]])
                pooled_b = analytical_b(pooled_y,pooled_p,pooled_g,factor)
                for year, y, p, g in [(early,ey,ep,eg),(late,ly,lp,risks_late[risk])]:
                    pooled_rows.append(dict(fold=fold, spec_id=spec, coefficient_source_years=f'{early},{late}',
                        assessment_year=year,risk=risk,high_target_weight=factor,analytical_b=pooled_b,
                        jointly_fitted_inner_diagnostic_not_forward_holdout=True,
                        **assess(y,p,g,pooled_b)))
    for name, values in [('annual_optimal_b_and_cost', rows), ('annual_risk_residual_correlation', correlations),
                         ('annual_risk_and_tail_groups', groups), ('earlier_to_later_transfer', transfers),
                         ('pooled_two_year_diagnostic', pooled_rows)]:
        pd.DataFrame(values).to_csv(OUT/(name+'.csv'), index=False)
    (OUT/'简短诊断.md').write_text('\n'.join([
        '仅分析5份真实内层年度/spec的MSE预测，q75与不对称轮控制逐值一致。解析系数不是新预测模型训练或已采用规则。残差为观测减预测；校正为p+b·g。',
        '', 'b*=Σwg(y−p)/Σwg²，分别计算单位权重与既有flat8相对目标权重；平移系数本身含年度内拟合，仅较早年度系数迁移下一年度是前向检查。',
        '', 'flat8下gate年度b：2019 −5.75、2020 +8.40、2021 +16.84。主两年合并b=12.07，2020/2021高值RMSE−2.61/−9.39%，普通日+7.79/+7.05%，整体+2.95/+0.80%；2020仍未达到原高值改善5%门槛。2020系数8.40前向用于2021：高值−7.37%、普通日+4.82%。',
        '', 'gate并不单调识别正残差：g>.75组2019平均残差−13.99，2020/2021为+4.32/+15.21。2020的>150仅2天，gate均值.481、tail均值72.88、残差均值104.33；简单按高风险抬升仍难完整捕捉漏识别极端日。',
        '', 'hist2020为固定blend，没有classifier，保存的gate_probability全0只是占位。固定sigmoid((tail−75)/15)可提供仅依赖预测值的候选风险；flat8最优b2018 +19.00、2019 −1.50。早年b迁移2019，高值RMSE+3.63%、普通日+24.61%，风险较大。两年合并b=9.86仍使2019高值+0.36%、普通日+12.23%。',
        '', '建议保留原每年度高值/整体/普通日guard，无改善回退b=0；不跨折统一强制正平移。gateNone不借用后年度classifier，softtail仅作预先固定并独立检查的候选。不要把高值均值偏差改善等同高值RMSE改善。',
        '', '所有计算只读取旧真实内层预测，无外层读取、无模型载入/拟合、无原输出修改。']),encoding='utf-8')
    audit = dict(status='passed', prefix_inner_prediction_files=5, q75_asym_MSE_controls_exact=True,
        no_outer_files_read=True, no_models_loaded=True, no_model_fits=True,
        coefficient_is_analytical_diagnostic_not_selected_rule=True,
        weight_factor_8_matches_existing_flat_8_relative_target_weights=True,
        forward_year_check_uses_earlier_coefficient_only=True,
        blend_probability_is_zero_placeholder=True, sigmoid_candidate_inputs='saved tail prediction only',
        formula='b*=sum_i[w_i*g_i*(y_i-p_i)]/sum_i[w_i*g_i^2]',
        source_sha256=hashes,
        output_sha256={str(p):sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='diagnostic_integrity_audit.json'})
    assert all(sha(p)==h for p,h in hashes.items())
    (OUT/'diagnostic_integrity_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(pd.DataFrame(rows)[['year','spec_id','risk','high_target_weight','analytical_b','rmse_all_change_pct','rmse_clean_change_pct','rmse_high_change_pct']].round(3).to_string(index=False))
    print(pd.DataFrame(transfers)[['fold','risk','high_target_weight','analytical_b','rmse_all_change_pct','rmse_clean_change_pct','rmse_high_change_pct']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
