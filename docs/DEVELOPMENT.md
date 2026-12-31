# 开发验证记录

以下编号保留在 [历史档案索引](../experiments/INDEX.csv) 中，档案范围为 `development`。正式科研目录排除下列开发验证。旧编号与原档案对应，供查阅配置、指标和负向记录。

| 编号 | 关键配置与结果 |
| --- | --- |
| [EXP-0002](../experiments/benchmark/EXP-0002_smoke-quality/README.md) | Smoke V1，80/10/10 场景、16 kHz、6 秒、四人、物理 M0。实际写入 100 场景、537,781,968 B，4 worker 用时 17.80 秒。说话人、录音路径和噪声录音跨集合交集均为零。续跑未重写场景。 |
| [EXP-0003](../experiments/benchmark/EXP-0003_pilot-quality/README.md) | Pilot V1，800/100/100 场景，暂定四阶鞋盒。中/英/混合 387/413/200，跨集合身份及录音交集为零。实测 5,377,706,046 B，8 worker 用时 113.05 秒。Smoke 嵌套于 Pilot。 |
| [EXP-0005](../experiments/neural/EXP-0005_pilot-neural-training/README.md) | Pilot V1 8 MIC，5,860 参数四区 CNN，AdamW/L1。两次在首个优化步前失败，原因是 CUDA 峰值采集早于分配器初始化。修复后用 AMP 运行 12 步并恢复至 16 步，验证 L1 从 0.12569 降至 0.10781，重载探针逐值一致。两进程 CPU/Gloo 完成 2 步，验证 L1 0.16483，最终参数逐值一致。 |
| [EXP-0006](../experiments/neural/EXP-0006_pilot-neural-inference/README.md) | 使用上述 16 步权重，Pilot V1 验证前 8 个场景，8 MIC 公共 M0。四算法 128 个区域评分行，失败 0。CNN SI-SDR −25.43 dB、SI-SDRi −15.90 dB。保留短训练的负向证据。 |
| [EXP-0007](../experiments/benchmark/EXP-0007_smoke_v2-quality/README.md) | Smoke V2，100 场景、559,974,198 B，生成用时 24.62 秒。逐场景公开阵列、口部位置和活动标签。全量回读及续跑校验通过，续跑新写 0。与 Pilot V2 共用开发资源和事件序列。 |
| [EXP-0010](../experiments/comparisons/EXP-0010_pilot_v1-evaluation/README.md) | Pilot V1 验证前 12 事件，公共 M0，8/2 MIC。Identity/DAS/MVDR 的平均 SI-SDR 在 8 MIC 为 −10.47/−16.07/−19.14 dB，在 2 MIC 为 −14.57/−19.07/−17.49 dB。V1 与 V2 事件内容不同，保留为描述性对照。 |
| [EXP-0013](../experiments/neural/spatialnet/EXP-0013_spatialnet-cpu-contract/README.md) | 8 MIC SpatialNet-small，NBSS 固定版本，随机模型用真实 2048 点片段检查四区输出、损失、梯度、STFT 和重载。1,589,688 参数，往返最大误差 5.22e−8，重载差为零。独立一次 CPU 优化步只验证接口。 |
| [EXP-0015](../experiments/neural/spatialnet/EXP-0015_spatialnet-gpu-smoke/README.md) | Pilot V2 8 MIC，4 秒裁剪、BF16、batch 2。首次因无噪声 SNR 空值退出，修复后完成 8 步，原始导出亦曾因本地路径字段被拒。固定 8 个验证场景 SI-SDR −30.00 → −15.76 dB，SI-SDRi −21.68 → −7.44 dB。独立 30 步单样本诊断中，活跃区 SI-SDR −25.43 → +10.08 dB，最后两路仍有极性反转。 |

已精简的派生图表可用各运行保留的 CSV/JSON 重新生成。原始运行、参考协议、数据划分、检查点校验和有效负向结果仍可追溯。


## 本地开发权重预览

以下七份现存文件仍有开发档案或续训引用，已保留。正式 EXP-0016 与 EXP-0017 的权重不在候选范围。

| 开发用途 | 权重目录后缀及文件 | 现有引用 |
| --- | --- | --- |
| CNN 两步 CPU | `448231f90e524eb7a9959bfd853aef56/step-2.pt` | 旧 EXP-0005 |
| CNN 12 步及续训 | `b56f25ae20f3455bb2fea1223ee177de/step-12.pt` | 旧 EXP-0005 与 16 步续训 |
| CNN 16 步 | `9555b1aab7904eeb83e6fc3e71a5cbeb/step-16.pt` | 旧 EXP-0005 与 EXP-0006 |
| CPU 接口诊断 | `e3d7deb78b6b4328a370e69a6b0a5aa0/step-1.pt`、`spatialnet-cpu-check-3e0f647874/untrained.pt` | 本地运行与旧 EXP-0013 |
| GPU Smoke | `00d2ed639b28426aaaabd994adfe9a50/best-8.pt`、同目录 `latest.pt` | 旧 EXP-0015 |

## 训练配置

实验组保存完整训练配置，训练控制台可以恢复组配置、修改未运行组或复制为新组。开始前展开实际生效配置可核对权重摘要、网络参数量和解析后的条件。组计划的默认 SpatialNet 损失为活跃区 Negative SI-SDR、全区 L1 和空区能量，默认权重分别为 1、0.1 和 1。CNN 默认全区 L1。自定义组合支持这三项以及时域 MSE、Negative SNR 与 Negative SD-SDR。联合损失按非负权重相加，记录各项原值和加权值。空间网络支持层数、隐藏与前馈维度、注意力头、压缩维度、核尺寸、卷积分组及 Dropout 的配置。CNN 支持通道宽度。Adam、AdamW、固定及指数学习率可配。SpatialNet 支持原生 8 MIC 和 6 MIC，固定 STFT 为 512/256 Hann。

### EXP-0010 幅度与极性研究

已完成同一批 32 个完整验证场景的 A/B/C/D 1000 步和 A/D 4000、12000 步对照，以及公共 116000 步基线的 CPU 诊断。逆相固定出现在 FR 和 RR，较高 L1 权重减轻放大和空区能量。以冻结的有符号分区增益作为当前同域后处理基线，自适应 M0 尺度恢复作为模型增益变化时的候选。后续损失研究可针对新初始化、跨条件符号稳定性、动态幅度和空区误激活，优先在小预算配对对照中比较目标归一化 L1 或尺度敏感 SNR。恢复与验证的配置和实测见 [EXP-0010 阶段档案](../experiments/neural/R-a93ac905fe9041d5829cfe8ab60feb43_research/README.md)。

尺度恢复与波形重建的后续研究见 [EXP-0011 正式档案](../experiments/neural/R-4ba6f8e2348e40c9baa5822345f8dd6f_research/README.md)。

## 8／6 MIC 四区基线操作

1. 在实验下配置「八麦基线」和「六麦基线」组，均选择 SpatialNet-small、`small_v2` 和随机初始化。复制组配置后调整麦数，展开「实际生效配置」核对参数量、通道顺序和 M0。按相同步数保存检查点。
2. 在评测页选定共同的划分、起点和场景数。选择「四区基线」指标预设，纳入有人区波形 SNR。在「同条件批量评测」勾选「MIC 与通道布局」，加入两组相同步数及保存角色的检查点。八麦保存的场景方案也支持以六麦为第一个对象预览。
3. 固定增益在每个检查点上分别拟合，训练范围和分片摘要保持一致。在机制研究中为各自检查点登记固定增益方案。原始输出与固定增益输出各用一组对照。
4. 在对照分析选「按区域查看」，核对空区功率分布和最大值场景。用「逐场景指标、修订与计时」追溯每个检查点的记录。配对差值按共同有效的场景和座区匹配，再按场景汇总。

### EXP-0012 全验证集配对评测

在「科研实验 → EXP-0012 → 评测 → 新建评测」选择「常规科研评测」和「实验组横向对照」。使用 `small_v2` 验证集，起点 0，数量 1000。两组均选择累计 120000 步的「该步最终状态」，声明「MIC 与通道布局」为研究变量。核验八麦与六麦均使用 SpatialNet-small 完整模型，输出按 FL、FR、RL、RR 排列，目标为物理 M0 混响源图像。首轮保留原始输出，检查点均无内置固定增益。

训练前验证只增加监控读数。预检仍比较随机初始化规则、实际步数、检查点选择规则、其余训练控制条件、场景与分片摘要、参考和输出处理。二麦阵列使用登记的 M9 输入参考，传统算法按公开几何对齐至同一物理 M0 目标。SpatialNet-small 当前登记的模型结构支持八麦和六麦，其他阵列还须有各自可严格加载的检查点。

指标可选「完整科研评测」，覆盖输出 SNR、SD-SDR、增益与极性、STOI 和 PESQ-WB。基础指标含 SI-SDR、SI-SDRi、区域串扰和空区功率。确认两组场景范围一致后，在「对照集合」查看配对差值和逐场景记录。固定增益对照另立方案，各组在相同训练场景范围分别拟合。
