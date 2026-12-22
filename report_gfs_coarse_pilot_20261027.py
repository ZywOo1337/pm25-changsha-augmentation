"""Deliver all paired, matched-date forecast results from the fixed-cycle pilot."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/forecast_gfs_coarse_pilot_20261027';R=OUT/'report'
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    audit=js(OUT/'independent_verification.json');assert audit['passed'];train=js(OUT/'training_completion.json');decision=js(OUT/'adoption_decision.json')
    pred=pd.read_csv(OUT/'predictions.csv',float_precision='round_trip');met=pd.read_csv(OUT/'metrics.csv',float_precision='round_trip');gfs=pd.read_csv(OUT/'gfs_features_by_target_date.csv')
    a=pred[pred.arm=='NO_GFS'].sort_values('date').reset_index(drop=True);b=pred[pred.arm=='WITH_GFS'].sort_values('date').reset_index(drop=True)
    assert a.date.tolist()==b.date.tolist() and (a.evaluable==b.evaluable).all() and (a.complete24==b.complete24).all()
    np.testing.assert_allclose(a.reference_pm25,b.reference_pm25,equal_nan=True,atol=0,rtol=0)
    m=met[met.scope=='all_available'].set_index('arm');c=met[met.scope=='complete24'].set_index('arm');R.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,'savefig.dpi':250})
    fig,axs=plt.subplots(1,3,figsize=(11,3.8))
    for ax,x,label in zip(axs,[a,b],['不加入GFS预报','加入GFS预报']):
        g=x[x.evaluable];high=g.reference_pm25>75
        ax.scatter(g.reference_pm25[~high],g.prediction[~high],s=8,c='#b5b8bb',alpha=.55,rasterized=True)
        ax.scatter(g.reference_pm25[high],g.prediction[high],s=20,facecolors='none',edgecolors='#a87642',lw=.8)
        lim=max(250,float(g[['prediction','reference_pm25']].max().max())*1.05);ax.plot([0,lim],[0,lim],'--',color='#555',lw=.8)
        ax.set(xlim=(0,lim),ylim=(0,lim),aspect='equal',xlabel='档案参考 / (μg·m⁻³)',title=label)
        ax.text(.05,.96,f"n = {int(m.loc[x.arm.iloc[0],'n'])}\nRMSE = {m.loc[x.arm.iloc[0],'rmse_all']:.2f}\n高值RMSE = {m.loc[x.arm.iloc[0],'rmse_high']:.2f}",transform=ax.transAxes,va='top')
        ax.spines[['top','right']].set_visible(False)
    axs[0].set_ylabel('预测 / (μg·m⁻³)');axs[2].axis('off')
    rows=['整体RMSE','高值RMSE','普通日RMSE','过程漏报','过程误报','匹配峰时MAE（天）']
    keys=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']
    cell=[[f'{m.loc["NO_GFS",k]:.2f}',f'{m.loc["WITH_GFS",k]:.2f}'] for k in keys]
    table=axs[2].table(cellText=cell,rowLabels=rows,colLabels=['无GFS','有GFS'],loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1.,1.5)
    fig.subplots_adjust(left=.08,right=.91,bottom=.21,wspace=.62,top=.85)
    fig.suptitle('同一训练日、同一预测日期：GFS预报对照',fontsize=13)
    fig.text(.5,.04,'单个历史开发折；GFS实际发布时间未核实。灰点≤75，空心点>75 μg·m⁻³。',ha='center',fontsize=9)
    for ext in ['png','pdf','svg']:fig.savefig(R/f'01_共同日期预测对照.{ext}',facecolor='white')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,3.4));ax.plot(pd.to_datetime(a.date),a.reference_pm25,color='#222',lw=1.1,label='档案参考')
    ax.plot(pd.to_datetime(a.date),a.prediction,color='#8b6b52',lw=.9,label='无GFS');ax.plot(pd.to_datetime(b.date),b.prediction,color='#197c87',lw=.9,label='有GFS')
    ax.set_ylabel('PM₂.₅ / (μg·m⁻³)');ax.set_ylim(bottom=0);ax.spines[['top','right']].set_visible(False);ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.legend(ncol=3,frameon=False,loc='upper left');fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.85)
    fig.suptitle('完整开发年度：参考与预测',fontsize=13);fig.text(.5,.04,'缺GFS时两方案同时缺测；未平移曲线。',ha='center',fontsize=9)
    for ext in ['png','pdf','svg']:fig.savefig(R/f'02_完整年度过程对照.{ext}',facecolor='white')
    plt.close(fig)
    def table(scope):
        lines=['|方案|n|整体RMSE|高值RMSE|普通日RMSE|高值日漏检|普通日误判|过程漏报|过程误报|匹配峰时MAE/天|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name,label in [('NO_GFS','无GFS'),('WITH_GFS','有GFS')]:
            v=scope.loc[name];lines.append(f'|{label}|{int(v.n)}|{v.rmse_all:.3f}|{v.rmse_high:.3f}|{v.rmse_clean:.3f}|{int(v.missed_high_count)}|{int(v.false_alarm_count)}|{int(v.n_missed_events)}|{int(v.n_false_predicted_events)}|{v.matched_peak_time_mae:.3f}|')
        return '\n'.join(lines)
    for x in [a,b]:
        x.to_csv(R/f'{x.arm.iloc[0]}_完整日历预测.csv',index=False,encoding='utf-8-sig')
    evaluation_count=int(a.evaluable.sum());all_ref=int(a.reference_pm25.notna().sum());all_high=int((a.reference_pm25>75).sum());covered_high=int(((a.reference_pm25>75)&a.evaluable).sum())
    lines=['# 固定起报GFS粗时效可行性实验','',
      '本实验是单个已反复用于开发的历史折，基于同一预先固定训练和评价日期，不能宣称独立泛化或正式业务预测。GFS前一日00 UTC起报至本地D00预留16小时，其历史实际发布时刻仍未核实。','',
      f'计划训练日2017-01-01至2018-02-20，训练匹配{train["train_dates"]}日；开发评价2018-03-01至2019-02-28，365日中共同预测{train["inference_dates"]}日、共同有效参考{evaluation_count}/{all_ref}日；有效参考高值覆盖{covered_high}/{all_high}日。缺GFS的日期在两方案同时缺失，不使用未来实况补齐。','',
      '## 主评价：至少20小时档案参考','',table(m),'',
      '## 敏感性：完整24小时档案参考','',table(c),'',
      '## 方法与限定','',
      '固定本地28.25°N、113.00°E格点和上一日00 UTC单次起报，采样f015/f024/f033/f042四个时效、对小时结束时刻lead17至40作线性插值；这是9小时粗时效假设，不是3小时原始时效的完整重建。历史NCSS文件统计过程标记未知，不能称插值为已验证的气象统计口径。U/V选10米、相对湿度选2米，取4个6小时段及全日均值。预测DI为逐小时预报边界层高度×10米风速的均值，仅是通风代理。',
      '两组均沿用相同三城历史PM/NO₂/O₃_8h、历史环境、A²保持率训练和完整24小时训练监督；实验组额外使用前述气象预报特征。真实未来环境不输入预测。两组4个HGB头的训练日、预测日和标签完全一致。无GAN拟合，也无新增物化软约束。','',
      f"预先固定采用判据：{str(decision['passed'])}。单折即便全部门槛通过仍不自动作为业务模型，须等待独立验证及发布时间核实。",'',
      '原始预测数据经独立逐文件日期、时效、格点、变量、单位、模型重放和指标核验，见 independent_verification.json；所有失败/缺测/日志和缓存保留。时标、O₃_8h及天气上游CTGAN仍未完全核实，RI为混合统计代理而非守恒。',
      '', '[GDEX历史GFS原始数据集](https://gdex.ucar.edu/datasets/d084001/)；[来源与边界](E:/2026论文2/pm25_experiment/diagnostics/weather_forecast_sources_20261027/来源调查.md)。']
    (R/'本轮结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (R/'report_receipt.json').write_text(json.dumps(dict(report_complete=True,independent_audit_passed=True,figures=['01_共同日期预测对照','02_完整年度过程对照'],matched_train_n=train['train_dates'],matched_evaluation_n=evaluation_count,operational_model_adopted=False),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
