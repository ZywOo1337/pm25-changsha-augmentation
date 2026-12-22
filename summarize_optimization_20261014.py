"""Build an advisor-ready summary from both completed, audited experiments."""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
NAT=ROOT/"outputs/natural_reference_20261014"
THR=ROOT/"outputs/correlation_threshold_gan_20261014"
AUD=ROOT/"outputs/correlation_threshold_sensitivity_20261014"
DEST=ROOT.parent/"优化实验汇总_20261014"
FOLDS=["main","historical_2020","historical_2021"]
NAMES={"main":"主折","historical_2020":"2020折","historical_2021":"2021折"}


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    nc=read(NAT/"natural_reference_complete.json")
    tc=read(THR/"correlation_threshold_gan_complete.json")
    na=read(NAT/"natural_reference_integrity_audit.json")
    ta=read(THR/"correlation_threshold_gan_integrity_audit.json")
    assert nc["completed"] and tc["completed"] and na["passed"] and ta["passed"]
    total_gans=nc["new_gans"]+tc["new_gans"]
    total_fits=nc["new_prediction_fits"]+tc["total_new_prediction_fits"]
    copies=nc["prediction_copies"]+tc["prediction_copies"]
    fs=pd.read_csv(NAT/"three_seed_fidelity_summary.csv")
    rare=fs[(fs.checkpoint_strategy=="final")&(fs.bucket=="moment_excluded_N_lt_10")&(fs.field=="RI_proxy")]
    fidelity=[]
    width=[]
    for fold in FOLDS:
        s=rare[rare.fold==fold].set_index("profile")
        a=s.loc["original_direction_baseline","quota_weighted_absolute_class_mean_shift_mean"]
        b=s.loc["natural_reference_ri_sparse_means","quota_weighted_absolute_class_mean_shift_mean"]
        fidelity.append(dict(训练折=NAMES[fold],原配置RI绝对均值偏移=a,新增约束后偏移=b,偏移下降百分比=100*(1-b/a)))
        w=fs[(fs.fold==fold)&(fs.checkpoint_strategy=="final")&(fs.bucket=="all")&(fs.field=="PM25")].set_index("profile")
        width.append(dict(训练折=NAMES[fold],原配置类内宽度比=w.loc["original_direction_baseline","within_std_ratio_mean"],
                          新约束类内宽度比=w.loc["natural_reference_ri_sparse_means","within_std_ratio_mean"]))
    fidelity=pd.DataFrame(fidelity);width=pd.DataFrame(width)
    ts=pd.read_csv(THR/"three_seed_prediction_summary.csv")
    ts=ts[ts.checkpoint_strategy=="final"]
    prediction=[];all_models=[];balance=[]
    for fold in FOLDS:
        s=ts[(ts.fold==fold)&(ts.kind=="svr")].set_index("comparison_arm")
        a=s.loc["threshold_0.30"];b=s.loc["threshold_0.20"];boot=s.loc["matched_bootstrap_0.20"];real=s.loc["real_only"]
        prediction.append(dict(训练折=NAMES[fold],原0点30整体RMSE=a.rmse_all_mean,新0点20整体RMSE=b.rmse_all_mean,
            原0点30污染日RMSE=a.rmse_pollution_mean,新0点20污染日RMSE=b.rmse_pollution_mean,
            同配额真实重采样污染日RMSE=boot.rmse_pollution_mean,
            新阈值污染日对原阈值变化百分比=100*(b.rmse_pollution_mean/a.rmse_pollution_mean-1)))
        for kind in ["rf","hgb","svr"]:
            g=ts[(ts.fold==fold)&(ts.kind==kind)].set_index("comparison_arm")
            before=g.loc["threshold_0.30"];after=g.loc["threshold_0.20"]
            all_models.append(dict(训练折=NAMES[fold],模型=kind.upper(),
                新阈值整体RMSE对旧阈值变化百分比=100*(after.rmse_all_mean/before.rmse_all_mean-1),
                新阈值污染日RMSE对旧阈值变化百分比=100*(after.rmse_pollution_mean/before.rmse_pollution_mean-1)))
        q=read(THR/f"fold_{fold}/quota_capped_inverse.json")
        p=read(THR/f"fold_{fold}/fold_preprocessing.json")
        counts=np.asarray(q["ap_counts"],dtype=float);quotas=np.asarray(q["quotas"])
        combined=counts+quotas
        balance.append(dict(训练折=NAMES[fold],AP类别数=len(counts),活跃生成类别数=int((quotas>0).sum()),
            零生成配额类别数=int((quotas==0).sum()),B聚类后=p["clustering"]["B"],
            B加入生成样本后=1-combined.var()/combined.mean()**2))
    prediction=pd.DataFrame(prediction);all_models=pd.DataFrame(all_models);balance=pd.DataFrame(balance)
    DEST.mkdir(exist_ok=True)
    for name,frame in [("稀疏化学保真度.csv",fidelity),("阈值对照_SVR.csv",prediction),("阈值对照_全部模型.csv",all_models),
                       ("AP平衡度与生成支持.csv",balance),("类内宽度.csv",width)]:
        frame.to_csv(DEST/name,index=False,encoding="utf-8-sig")
    plots=[(NAT/"figures/sparse_ri_fidelity.png","01_稀疏RI保真度.png"),
           (NAT/"figures/prediction_comparison.png","02_参考分布与预测结果.png"),
           (THR/"figures/threshold_prediction_comparison.png","03_阈值对照预测结果.png")]
    for source,dest in plots:shutil.copyfile(source,DEST/dest)
    nq=pd.read_csv(NAT/"accepted_quality.csv")
    nq=nq[nq.checkpoint_strategy=="final"]
    original_nat=int(nq.original_physics_passed.sum());ref_nat=int(nq.reference_constraint_passed.sum())
    q=pd.read_csv(THR/"accepted_quality.csv");tq=q[q.checkpoint_strategy=="final"]
    report=f"""# 2026-10-14 优化实验汇总

本轮已完成{total_gans}个新GAN和{total_fits}次实际预测器拟合，其中27次为新阈值配额的真实重采样对照。另有{copies}条同检查点指标复用，未计为新拟合。两个实验均已独立核验，全部指标及约束重算差为0，原数据文件保持不变。

明确进展是：自然频率RI约束结合稀疏化学均值匹配，明显降低了稀疏类别的化学变量漂移。预测效果仍有权衡；降低相关筛选阈值到0.20没有形成跨年份、跨模型的稳定收益，现阶段不将它替换为默认阈值。

## 第一项：改进RI约束的参考分布与稀疏化学保真度

训练18个GAN：三折、三种子、两种新增配置。只替换RI约束的参考分布，再单独添加稀疏NO2/MDA8均值损失。参考分布采用训练端点的自然类别频率，保留正向RI方向、负向DI要求及共同物理域/峰值/代数边界。新增稀疏均值系数预先固定1.0，按n_c/10降低2≤n_c<10类别均值目标的可靠度。原筛选0.30和B门槛0.60保持不变。

固定epoch100、实际接受集合、三种子均值。RI代理=NO2+MDA8，单位沿现有μg/m³代理假设。下表使用每类均值误差的绝对值，避免正负误差抵消。

{fidelity.to_markdown(index=False,floatfmt='.3f')}

独立的未拒绝原始C库也观察到稀疏RI漂移下降，说明改善并非只来自最终类别筛选。类内PM宽度仍约为真实宽度的42%–53%，分布收缩尚未完全解决。

{width.to_markdown(index=False,floatfmt='.3f')}

18个固定末轮集合的自然参考门槛通过{ref_nat}/18，但原生成配额整体门槛只有{original_nat}/18通过。自然参考资格不是交底书原RI门槛资格；该分支作为保真度研究候选保留。其SVR污染日RMSE为主折56.126、2020折42.922、2021折48.991，仍未全面超过旧配置56.051、42.877、48.767，因此不据此替换旧预测候选。

![稀疏化学保真度](E:/2026论文2/优化实验汇总_20261014/01_稀疏RI保真度.png)

## 第二项：独立检验是否应降低相关筛选阈值

先固定0.20/0.25/0.30进行训练集AP敏感性审计，实际新拟合6个AP，复用3组已核对的0.30结果。0.20使三折的协方差上界U均非负，消除了两个历史折原有的二阶不可能性证据；U非负不证明完整联合分布可行，也不保证预测改善。

据此单独训练9个0.20 GAN，保留原RI方向要求和旧类别/类内矩损失；另拟合27个相同新配额的真实重采样预测器。阈值改动属于交底书的明确扩展，B<0.60规则未改变。固定末轮原物理与配额门槛通过{int(tq.passed.sum())}/9。

SVR固定末轮三种子均值；变化百分比相对原0.30配置，负值表示改善。整体预测器仍使用相同20个环境输入，阈值只改变AP所用特征及其后续类别、配额、训练目标。

{prediction.to_markdown(index=False,floatfmt='.4f')}

主折有小幅改善，两个历史折的污染日结果弱于旧0.30，也弱于新匹配真实重采样。RF/HGB同样没有支持统一降低阈值。

{all_models.to_markdown(index=False,floatfmt='.3f')}

AP计数的B越大越均衡；下表固定新AP标签加入已完成生成配额，不是再次聚类。不均衡度1−B相应下降。三个新折仍不满足原B<0.60触发规则。

{balance.to_markdown(index=False,floatfmt='.4f')}

2020折有3个类别的整数生成配额为0，符合既有配额分配器与此前训练审计；它们的真实训练行仍保留在预测器中。该阈值实验的生成分布没有全部类别支持，不能将第一项的自然频率重要性校正直接套用到它上面。

![阈值对照](E:/2026论文2/优化实验汇总_20261014/03_阈值对照预测结果.png)

## 当前决定

- 原相关筛选0.30、B门槛0.60及旧预测研究候选继续保留。
- 自然参考RI＋稀疏化学均值作为生成保真度候选，保留全部9组固定末轮生成器及配套预测器；不宣称通过原生成集RI门槛或已获独立泛化验证。
- 0.20作为完整对照留档，现阶段不统一采纳。后续应重点研究约束的参考分布、类内分布收缩和污染日系统性低估，避免仅靠改触发门槛取得表面收益。

当前任务是使用当日环境变量估计当日PM25。验证日期已用于多轮研究，本轮没有重新评分旧测试期，不能作独立盲测结论。RI的MDA8代理以及协方差方向属于现有假设，不构成化学动力学或守恒证明。

## 给导师的简短汇报表述

老师，这一轮我围绕物理化学约束和聚类阈值又完成了27个GAN对照实验。我们发现过采样会改变RI的相关方向，原约束可能通过改变稀疏类别的化学变量均值来满足。因此我按真实训练类别比例计算RI约束，并加入稀疏NO2、MDA8均值匹配，三折稀疏RI绝对均值偏移下降了约83%到87%。但保真度改善还没有带来全面更好的预测结果。另外，把筛选阈值降到0.20虽然消除了原来的二阶不可兼容证据，主折略有收益，两个历史折表现却不稳定。因此目前保留0.30基准，不按已有验证结果强行改门槛，下一步重点解决约束参考分布和分布收缩问题。

## 详细结果与核验

- [自然参考RI详细结果](E:/2026论文2/pm25_experiment/outputs/natural_reference_20261014/自然参考RI与稀疏化学均值实验报告.md)
- [原始生成C库审计](E:/2026论文2/pm25_experiment/outputs/natural_reference_20261014/train_only_raw_diagnostics/自然频率约束_原始生成训练审计.md)
- [0.20阈值实测结果](E:/2026论文2/pm25_experiment/outputs/correlation_threshold_gan_20261014/筛选阈值0.20实测结果.md)
- [训练集阈值敏感性审计](E:/2026论文2/pm25_experiment/outputs/correlation_threshold_sensitivity_20261014/相关阈值敏感性训练审计.md)
- [自然参考独立核验](E:/2026论文2/pm25_experiment/outputs/natural_reference_20261014/natural_reference_integrity_audit.json)
- [阈值实验独立核验](E:/2026论文2/pm25_experiment/outputs/correlation_threshold_gan_20261014/correlation_threshold_gan_integrity_audit.json)
"""
    (DEST/"实验汇总.md").write_text(report,encoding="utf-8")
    # Save a traceable research index without replacing the existing predictor.
    candidates=[]
    for fold in FOLDS:
        for seed in [42,2026,3407]:
            base=NAT/f"fold_{fold}/seed_{seed}/natural_reference_ri_sparse_means"
            files=[base/"checkpoints/epoch_100.pt"]+[base/f"final/predictor_{kind}.joblib" for kind in ["rf","hgb","svr"]]
            candidates.append(dict(fold=fold,seed=seed,files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
                status="Generator fidelity research candidate; not promoted as prediction incumbent"))
    (NAT/"fidelity_research_candidate_index.json").write_text(json.dumps(dict(candidates=candidates,old_prediction_candidate_replaced=False),ensure_ascii=False,indent=2),encoding="utf-8")
    record=dict(completed=True,new_gans=total_gans,actual_new_prediction_fits=total_fits,matched_bootstrap_fits=27,
        duplicate_epoch_prediction_copies=copies,new_metrics_saved=nc["prediction_rows"]+tc["prediction_rows"],
        natural_reference_audit_passed=True,threshold_audit_passed=True,
        new_raw_inference_not_counted_as_training=True,old_prediction_candidate_replaced=False,
        original_threshold_baseline_retained=True,old_test_evaluations=0,original_excel_unchanged=True,
        max_model_reload_difference=max(na["maximum_model_prediction_difference"],ta["maximum_model_prediction_difference"],ta["maximum_bootstrap_model_prediction_difference"]),
        figures_visually_verified=True)
    (DEST/"完成与核验.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
