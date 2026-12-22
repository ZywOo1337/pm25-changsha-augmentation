from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics/daily_provenance_20261021"
DATA = ROOT / "data/archived_day_reference_v1_20261021"
CITIES = ["长沙","湘潭","株洲"]


def main():
    audit = json.loads((OUT/"independent_verification.json").read_text(encoding="utf-8"))
    assert audit["passed"]
    profile = pd.read_csv(OUT/"全部字段与时间_配对核查.csv")
    selected = pd.read_csv(OUT/"仅用早期数据选定的来源匹配.csv")
    days = pd.read_csv(OUT/"固定来源匹配_全部日期.csv")
    folds = pd.read_csv(DATA/"fold_availability.csv")
    receipt = json.loads((DATA/"build_receipt.json").read_text(encoding="utf-8"))
    coverage = pd.read_csv(OUT/"三城档案可用性.csv")
    plt.rcParams.update({
        "font.family":["Times New Roman","SimSun"],"font.size":10,
        "axes.unicode_minus":False,"axes.linewidth":.8,
        "xtick.direction":"in","ytick.direction":"in","pdf.fonttype":42,
        "svg.fonttype":"none","savefig.dpi":240})
    fig, axes = plt.subplots(1,2,figsize=(9.4,3.8))
    colors = {"长沙":"#276b94","湘潭":"#42845a","株洲":"#a86d42"}
    for city in CITIES:
        p = profile[(profile.city==city)&(profile.variable=="PM25")&
                    (profile.field=="PM2.5_24h")&(profile.period=="training_prefix")&
                    profile.offset.between(20,36)].sort_values("offset")
        axes[0].plot(p.offset,p.MAE,"o-",ms=3,lw=1.2,color=colors[city],label=city)
    axes[0].axvline(29,color=".5",ls=":",lw=.8)
    axes[0].set_title("(a) 三城PM₂.₅：发布整点与原表的匹配",loc="left",fontsize=10)
    axes[0].set_ylabel("与原表的平均绝对差异 / (μg·m⁻³)")
    axes[0].set_xticks([20,24,29,32,36],["当日20时","次日0时","次日5时","次日8时","次日12时"])
    axes[0].tick_params(axis="x",labelsize=8)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False,fontsize=9)
    for variable, field, color, label in [
        ("PM25","PM2.5_24h","#276b94","PM₂.₅：24小时字段"),
        ("NO2","NO2_24h","#906496","NO₂：24小时字段"),
        ("MDA8","O3_8h_24h","#a86d42","O₃：日最大8小时字段"),
    ]:
        p = profile[(profile.city=="长沙")&(profile.variable==variable)&
                    (profile.field==field)&(profile.period=="training_prefix")&
                    profile.offset.between(20,32)].sort_values("offset")
        axes[1].plot(p.offset,p.MAE,"o-",ms=3,lw=1.2,color=color,label=label)
    axes[1].set_title("(b) 长沙不同污染物的匹配时点",loc="left",fontsize=10)
    axes[1].set_xticks([20,24,29,32],["当日20时","次日0时","次日5时","次日8时"])
    axes[1].tick_params(axis="x",labelsize=8)
    axes[1].set_ylim(bottom=0)
    axes[1].legend(frameon=False,fontsize=8.5,loc="upper left")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlabel("档案字段的发布整点")
    fig.text(.5,.025,"仅用2018-02-21及以前数据；各曲线在同一变量的共同完整日期上比较。相似性不等于已找回预处理流程。",
             ha="center",fontsize=8.5)
    fig.subplots_adjust(left=.09,right=.985,bottom=.24,top=.90,wspace=.23)
    for ext in ["png","pdf","svg"]:
        fig.savefig(OUT/f"污染物来源时点核查.{ext}")
    plt.close(fig)
    table = []
    for city in CITIES:
        p = selected[(selected.city==city)&(selected.variable=="PM25")].iloc[0]
        o = selected[(selected.city==city)&(selected.variable=="MDA8")].iloc[0]
        table.append(f"|{city}|次日{int(p.offset)%24:02d}:00|{int(p.train_n)}|{p.train_MAE:.2f}|"
                     f"{int(p.followup_n)}|{p.followup_MAE:.2f}|次日{int(o.offset)%24:02d}:00|")
    fold_rows = []
    for r in folds.itertuples():
        fold_rows.append(f"|{r.fold}|{r.n_train_pollutants}|{r.n_train_history7}|"
                         f"{r.n_eval_calendar}|{r.n_eval_pollutants}|{r.n_eval_history7}|")
    text = f"""# 日窗口与参考来源核查（2026-10-21）

本轮没有新训练。进一步检查了2185个历史日标签对应的档案，以明确原表值的统计时间和可追溯程度。第一、第三峰此前已经对齐；第二峰的原表值196.04仍未被证实为原始监测日均值。原表完整评分、旧模型及专利GAN结果均保留。

## 新发现：PM₂.₅与MDA8的匹配时点不同

对每个城市、每个变量，在同一组完整日期上比较96种“字段×时点”组合：1小时/24小时字段，以及当天00时至次日23时。只用2015-03-01至2018-02-21排序选取平均绝对差异最小的组合；固定后再看历史后续日期。没有为9月21日挑时点，也没有平移模型预测。

|城市|PM₂.₅最相近的24小时字段|早期配对天数|早期MAE|后续配对天数|后续MAE|MDA8最相近字段时点|
|---|---|---:|---:|---:|---:|---|
{chr(10).join(table)}

单位μg/m³。匹配统计只覆盖48个候选时点、两个字段均完整的共同日期；没有按标签大小或误差剔除样本，但这个完整日期集合本身不能代表缺档日期。历史后续年份已用于其他开发工作，不能称为新的独立测试。

长沙PM₂.₅在同一643个早期日期上，与次日00时24小时字段的MAE为5.13，与次日05时为0.71；对应812个后续日期为4.14与0.60。不是由于分别选择了不同日期。2018-12-01原表265.4，对应次日05时档案266；2021-01-05原表187.8，对应次日05时档案187。

NO₂的最优发布时点在次日04—05时附近，但长沙04时与05时MAE仅相差约0.012，不应把04时当成已经确定的精确规则。MDA8三城均更接近次日00时的O3_8h_24h字段。

这个规律支持“PM和NO₂的日窗口可能比MDA8延后”的解释。相似性仍不能证明原始预处理确实按该方式生成；城市与站点聚合、四舍五入、源站质量审核也会带来差异。湘潭在两个大峰上的源间差异比长沙大，进一步说明不能只凭数值相近就认证来源。

## 第二峰仍不可恢复

2019-09-21的三城PM、NO₂、MDA8共9个原表值，对应上述固定匹配整点的档案全部缺失。前期国控站点档案同样只保留00、01、02、03、16时，不能补齐。另一公开历史平台本次访问受限/超时，没有取得可核验的日值，未将搜索摘要或估算结果当标签。

按档案日期00—23窗口，长沙只有5小时；按区间结束时标D01—D+1 00，只有4小时；按此前最相近的D06—D+1 05窗口，只有1小时。三个窗口均不足以构造本次要求的参考均值。因此，“这个值可能存在插补或统计口径问题”仍是需要核实的判断；没有依据给出其正确替代值。

官方月报与196.04的条件性冲突及标准解释，见上一轮 `second_peak_review_20261020/第二个峰专项复核.md`。本轮没有扩大结论为“已证明CTGAN制造了该峰”。

## 已实现的数据构建改动

在新目录 `data/archived_day_reference_v1_20261021` 建立独立研究参考：

- 保留2185个日历行和原表三项污染物；新列明确命名为PM25_archived_mean、NO2_archived_mean、MDA8_published_end，避免旧脚本误当成同一数据版本。
- 采用区间结束时标D01—D+1 00。PM/NO₂要求城市档案至少20个有效小时，同时保留24小时全部齐全标记。
- MDA8用次日00时发布字段，并检查D08—D+1 00至少14个有效8小时字段。没有把“城市平均8小时值的最大值”冒充“各站点日最大8小时值的城市平均”。
- 缺档就保留NaN，记录覆盖、来源起止时间、目标原始/插补来源未知。没有前向填充、插值、原表标签回退或预测值代替。
- 构造七日历史时保留连续日历，检查前7日及当天均可用；不会删掉缺失日期后把不连续的8行当8天。
- 训练划分检查实际最后来源时间。截止日期为2018-02-21时，最后可用日标签最多2018-02-20，以免读取21日标签所需的22日00时记录。数据上限2021-02-21也用同样规则处理，未取22日数值。

这是城市小时档案聚合的研究参考，**不是已经完成站点质量审核的官方城市日均值**：城市小时覆盖率不能保证每个站点均达标，历史站点集合及原表气象窗口仍未核实。采用“至少20小时”的规则也不等于已满足全部官方有效性要求。日窗口采用历史标准的结束时标约定，但档案时区未被源端独立认证，仍按原记录时间标注。

长沙在此窗口下有2086个满足PM覆盖要求的日值；三城PM共同可用{receipt['three_city_PM25_days']}天，三城PM/NO₂/MDA8全部可用{receipt['three_city_all_pollutants_days']}天，满足七日连续历史及当天完整性的端点{receipt['eligible_7day_sequences']}个。

|历史折|训练期三城污染物完整日|训练期连续七日端点|评价日历天数|评价期污染物完整日|评价期连续七日端点|
|---|---:|---:|---:|---:|---:|
{chr(10).join(fold_rows)}

所有缺失日保留在台账中；这些覆盖子集不是比原任务更好的成绩。未以删去2019-09-21后的指标宣传模型提升。

## 对专利实验的影响

AP→低频类GAN→物理化学软约束→预测器的路线不变。应首先明确同一日的目标和污染物条件，再估计DI/RI的统计方向。RI仍是NO₂日均与O₃日最大8小时浓度之和，即使归属同一自然日也不是同一种平均算子，更不是化学守恒式。

下一轮可在明确参考版本和来源时间后做匹配对照：未扩充、GAN无物化约束、GAN有物化约束；所有组采用同一可用日期和输入。原表完整结果另行保留。尚未核实的气象窗口、站点聚合与原始插补范围仍须列为局限。

不会再以“把196.04拟合出来”作为当前可证实的修复目标；该日期的真实高值是否存在仍缺证据。此次解决的是参考构建中日窗口、来源标记和截止时间的可执行规则，模型准确率改善尚未验证。

## 核验与来源

独立脚本用不同的DataFrame按日分组重新解析2179份缓存档案，核对{audit['reference_cells_independently_recomputed']}个参考单元格，PM/NO₂最大数值差为0。检查原表未改、全部日历连续、第二峰不填补、训练来源不越界，完整记录于 `independent_verification.json`。

- [档案字段、来源及缺失说明](https://quotsoft.net/air/)。
- [HJ 663—2013，附录A及数据完整性要求](https://www.cnemc.cn/jcgf/dqhj/201706/P020181010540072997802.pdf)：用于2015—2021历史数据的统计口径解释，包含结束时标与站点聚合定义。

早期来源匹配与日窗口敏感性是诊断，不是找回原始脚本的证明；本轮零新模型拟合、零标签替换，未访问外层测试。
"""
    (OUT/"本轮结论.md").write_text(text,encoding="utf-8")
    (DATA/"README.md").write_text("""# 独立档案日参考 v1

本目录是单独的研究参考版本，不能冒充已修复的原xlsx，也不是官方认证城市日值。

每个城市保留完整日历、原表污染物、新参考、覆盖计数和来源时间；缺档保留NaN。
日窗口为档案结束时标D01—D+1 00。来源时区按原记录，尚未独立认证。
PM25_archived_mean/NO2_archived_mean：至少20个有效城市小时值的算术均值。
MDA8_published_end：次日00时的发布字段，另外要求当日08—24时至少14个8小时字段。
RI_proxy_archived仍是代理，不是反应速率或守恒关系。

不要将缺失目标用original_PM25、模型预测或GAN值填上；不能在删行后的压缩日历上构造滞后。
训练集必须检查source_stamp_last不越过训练截止日；数据总上限为2021-02-21。
calendar_availability.csv与fold_availability.csv只报告可用性，不提供新模型性能。
原表气象窗口与站点组成仍未完全核实。训练时应另建明确协议，保持全部方法同输入、同参考、同日期比较。
""",encoding="utf-8")
    print(OUT/"本轮结论.md")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
