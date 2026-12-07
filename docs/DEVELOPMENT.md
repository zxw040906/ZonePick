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

浏览器派生缓存由已校验的真实数据和检查点重新生成。本轮复核预览后清除 44 个单链接缓存数组，占 118,452,224 字节。B14 恢复证据、独立的诊断试听及旧测试的原始日志均保留。

### B16 后续科研配置

未来幅度与极性实验的候选起点是展示编号 EXP-0009 的 116000 步 best。L1 0.1 和 0.5、相同数据划分和模型结构的设计等待正式确认。B16 验收只使用独立 CPU 任务和真实验证集中的单场景对照，正式实验目录保留既有编号。

### B16.1 训练配置

实验组保存完整训练配置，训练控制台可以恢复组配置、修改未运行组或复制为新组。开始前展开实际生效配置可核对权重摘要、网络参数量和解析后的条件。组计划的默认 SpatialNet 损失为活跃区 Negative SI-SDR、全区 L1 和空区能量，默认权重分别为 1、0.1 和 1。CNN 默认全区 L1。自定义组合支持这三项以及时域 MSE、Negative SNR 与 Negative SD-SDR。联合损失按非负权重相加，记录各项原值和加权值。空间网络支持层数、隐藏与前馈维度、注意力头、压缩维度、核尺寸、卷积分组及 Dropout 的配置。CNN 支持通道宽度。Adam、AdamW、固定及指数学习率可配。SpatialNet 当前使用 8 MIC，固定 STFT 为 512/256 Hann。

### EXP-0010 幅度与极性研究

已完成同一批 32 个完整验证场景的 A/B/C/D 1000 步和 A/D 4000、12000 步对照，以及公共 116000 步基线的 CPU 诊断。逆相固定出现在 FR 和 RR，较高 L1 权重减轻放大和空区能量。以冻结的有符号分区增益作为当前同域后处理基线，自适应 M0 尺度恢复作为模型增益变化时的候选。后续损失研究可针对新初始化、跨条件符号稳定性、动态幅度和空区误激活，优先在小预算配对对照中比较目标归一化 L1 或尺度敏感 SNR。恢复与验证的配置和实测见 [EXP-0010 阶段档案](../experiments/neural/R-a93ac905fe9041d5829cfe8ab60feb43_research/README.md)。

普通 L1 权重研究阶段完成。后续的 EXP-0011 候选研究将检验尺度敏感损失与直接波形重建，着重考察跨初始化、跨条件的符号稳定性及能否减少后处理依赖。当前维持冻结模型后处理基线和既有验证范围，正式训练尚未立项。
