# 长沙 PM2.5 专利实验

最新进展为三轮优化与三种子复核。主结果见 `outputs/optimization_20261013_round3/最终循环优化报告.md`；前两轮的中间结果见 `outputs/optimization_20261013_batch1/循环优化结果报告.md`。第三轮增加实际扩充集的机理验收，避免反比例抽样后的化学方向反转。

新的完整循环入口：

```powershell
& 'E:\2026论文2\pm25_experiment\run_optimization.ps1'
```

入口依次运行核心检查、两轮验证优化、三种子机理比较、实际扩充集验收、三种子选优和报告。每次使用新的目录，重复同一网格是复现；新增研究问题应记录新的协议。全过程只用验证数据选参，已查看过的测试期作为回顾评价。

实验代码已经实现日尺度领域特征、训练期特征选择、AP 聚类、条件 LSTM WGAN-GP、物理化学约束、按类扩充和验证期比例选择。既有测试期已经查看过；后续报告中的该期结果属于回顾评价。

第四轮固定对照与历史滚动诊断见 [第四轮优化方案](第四轮优化方案.md)。运行 `run_quota_alignment.ps1` 可在新目录复现；它保留原触发规则的不扩充结论，将强制扩充机制实验明确分开，且不再次评估既有测试期。

本轮已完成 6 个新生成器和 270 次预测器实验拟合，结论见 [本轮优化结论与下一轮路线](本轮优化结论与下一轮路线.md)。全环境真实数据基线有较一致的改善；本轮逆频率 GAN 候选没有同时通过三种子的预测与最终物理验收。全特征和硬峰值拒绝属于明确扩展，不能称为严格原文复现。

后续全变量 GAN 的冻结设计见 [全变量GAN实验方案](全变量GAN实验方案.md)。`run_full_environment_gan.ps1` 可在新目录复现；24个GAN分别在主训练期及两个历史训练期拟合，不使用旧后期GAN代替历史折模型。共享硬峰值边界下，成对软损失对照检验DI/RI协方差贡献。

该轮现已完成：24个新GAN、174次有效预测器拟合，3个生成组配额失败并保留。主验证的SVR受控候选有小幅改善；整体最优HGB仍为真实数据基线。详见 [全变量GAN本轮结论](全变量GAN本轮结论.md)，模型、噪声敏感度和完整复算审计均已保存。

进一步固定物理系数优化重构、检查点与预处理的设计见 [重构与检查点实验方案](重构与检查点实验方案.md)。已完成24次GAN训练（含复训轨迹对照及早期诊断）、277次预测器拟合，复现入口 `run_checkpoint_optimization.ps1`。实际结论见 [继续优化实验结果](继续优化实验结果.md)，包括配额失败修复、微小预测增益及跨年退化，不称独立盲测。

先阅读 [实验方案](实验方案.md)。它说明变量映射、损失公式、各消融组、时间划分以及与交底书不同的实现细节。

## 实验配置

- `configs/pilot.json`：严格使用交底书 B<0.6 的触发逻辑，单种子试跑。当前 B≈0.793，因此不扩充。
- `configs/controlled_pilot.json`：明确跳过触发门槛，进行单种子主动扩充消融。用于研究峰值、扩散及化学约束的作用，不冒充严格触发流程的结果。
- `configs/full.json`：严格触发流程的三种子、更多训练轮次和比例网格。若开展主动扩充的三种子研究，另存配置并设 `force_augmentation_for_ablation=true`，不可覆盖或改名混淆既有实验。
- `configs/controlled_stable_pilot.json`：加入显式训练类别条件、类别平衡训练和更强的 critic。所有消融组共同使用这一结构，研究物理化学损失的额外贡献。
- `configs/controlled_stable_full.json`：稳定实现的三种子、150 对抗轮和权重敏感性配置。

## 运行

一条命令运行稳定实现、核心检查和结果分析，默认使用新建的时间戳输出目录：

```powershell
& 'E:\2026论文2\pm25_experiment\run_experiment.ps1'
```

正式三种子主动扩充配置：

```powershell
& 'E:\2026论文2\pm25_experiment\run_experiment.ps1' -Profile controlled_stable_full
```

严格交底书触发试跑：

```powershell
& 'E:\2026论文2\pm25_experiment\run_experiment.ps1' -Profile pilot
```

已经完成的输出目录不能覆盖。再次运行时请给 `run_experiment.py` 指定新的 `--output`。

当前有效扩充试验使用 `controlled_stable_pilot`。较早的 `controlled_pilot` 暴露了类别配额未完成问题，完整保留为训练诊断，不能将其候选当作已完成的增强数据。

主动扩充消融：

```powershell
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:PYTHONIOENCODING='utf-8'
& 'D:\anaconda\python.exe' 'E:\2026论文2\pm25_experiment\run_experiment.py' --config 'E:\2026论文2\pm25_experiment\configs\controlled_pilot.json' --output 'E:\2026论文2\pm25_experiment\outputs\controlled_pilot'
```

稳定实现及结果分析：

```powershell
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:PYTHONIOENCODING='utf-8'
& 'D:\anaconda\python.exe' 'E:\2026论文2\pm25_experiment\run_experiment.py' --config 'E:\2026论文2\pm25_experiment\configs\controlled_stable_pilot.json' --output 'E:\2026论文2\pm25_experiment\outputs\controlled_stable_pilot'
& 'D:\anaconda\python.exe' 'E:\2026论文2\pm25_experiment\analyze_results.py' --output 'E:\2026论文2\pm25_experiment\outputs\controlled_stable_pilot' --fixed-ratio 0.25
```

## 核心文件

- `physics.py`：可微派生变量计算、峰值和协方差方向约束、整数配额。
- `run_experiment.py`：时间隔离、特征选择、AP、GAN 训练、生成检查和预测评价。
- `tests/test_core.py`：约束方向与梯度、物理单位计算、配额和时间信息泄漏的核心检查。
- `prepare_dataset.py`：读取最终工作簿并保留原文件，提取 CSV 与来源审计。
- `analyze_results.py`：生成结果说明、图表及固定比例机理比较。

## 输出

每次运行保存 `config_used.json`、`environment.json`、`preprocessing.json`、`clustering.json`、训练损失、模型权重、生成样本与配额、验证搜索表、冻结的选优结果和测试预测。只有 `run_complete.json` 存在才表示主程序已完整结束。

`same_day` 是当天环境变量下的浓度估计，`next_day` 是使用过去 7 日的滚动一步预测。两者不能混为提前预报结果。

RI 使用 `RI_proxy=NO2+MDA8`。MDA8 按通用定义为臭氧日最大 8 小时平均，文件未给出独立单位字典。实验采用常用的 μg/m³ 约定并记录这一推断。用户指定的最终数据已插补，本工程没有可验证其上游拟合范围的逐单元格标记。

## 对结果的判断

约束能反向传播并不意味着一定改善预测。需要同时检查生成分布、约束实际激活情况、配额完成、验证选择和测试误差。pilot 只有一个种子，任何增益都应标作初步结果；不能据此声称三种子稳定性或统计显著提升。
