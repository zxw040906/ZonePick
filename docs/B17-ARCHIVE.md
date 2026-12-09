# B17 历史档案核对

按工作台实际科研目录与归档索引核对。内部编号和路径继续作为持久引用。各档案原始记录继续按原路径读取。

| 展示编号 | 历史内部编号 | 当前标题 | 归档相对路径 | 训练阶段 | 独立归档运行 | 增量评测 |
|---|---|---|---|---:|---:|---:|
| EXP-0001 | `EXP-0001` | 车厢声学仿真与 RIR 验证 | `benchmark/EXP-0001_cabin-rir-cache` | 0 | 1 | 0 |
| EXP-0002 | `EXP-0004` | 五种麦克风布局传统算法对比 | `comparisons/EXP-0004_pilot-classical-five-layouts` | 0 | 2 | 0 |
| EXP-0003 | `EXP-0008` | Pilot V2 数据集质量验证 | `benchmark/EXP-0008_pilot_v2-quality` | 0 | 3 | 0 |
| EXP-0004 | `EXP-0009` | 车厢空间声学与镜像声源诊断 | `benchmark/EXP-0009_v2-acoustic-diagnostics` | 0 | 2 | 0 |
| EXP-0005 | `EXP-0011` | Pilot V2 传统算法基线评测 | `comparisons/EXP-0011_pilot_v2-evaluation` | 0 | 1 | 0 |
| EXP-0006 | `EXP-0012` | 双麦克风原生参考通道评测 | `comparisons/EXP-0012_pilot-v2-native` | 0 | 1 | 0 |
| EXP-0007 | `EXP-0014` | Small V2 数据集质量验证 | `benchmark/EXP-0014_small_v2-quality` | 0 | 3 | 0 |
| EXP-0008 | `EXP-0016` | SpatialNet 区域拾音可行性验证 | `neural/spatialnet/EXP-0016_2026-12-02-spatialnet-small-8mic-pilot-v2-d086d46d` | 3 | 0 | 3 |
| EXP-0009 | `EXP-0017` | SpatialNet 基线模型训练与收敛分析 | `neural/spatialnet/EXP-0017_2026-12-02-spatialnet-small-8mic-small-v2-8d0490b0` | 4 | 0 | 6 |
| EXP-0010 | `R-a93ac905fe9041d5829cfe8ab60feb43` | SpatialNet输出幅度与极性约束研究 | `neural/R-a93ac905fe9041d5829cfe8ab60feb43_research` | 9 | 3 | 15 |
| EXP-0011 | `R-4ba6f8e2348e40c9baa5822345f8dd6f` | SpatialNet尺度校准与波形重建损失联合优化研究 | `neural/R-4ba6f8e2348e40c9baa5822345f8dd6f_research` | 4 | 0 | 8 |

独立归档运行含声学与数据质量诊断。增量评测列按最新记录 ID 计数，逐算法对象及各修订均经摘要校验。EXP-0011 的历史列表包含该实验自己的 8 条评测。其 10 项对照还引用了 EXP-0010 的 2 条基线记录。

| 展示编号 | 最新神经评测含完整计时 | 历史校准计时待核实 |
|---|---:|---:|
| EXP-0008 | 3 | 0 |
| EXP-0009 | 6 | 0 |
| EXP-0010 | 14 | 1 |
| EXP-0011 | 4 | 4 |

独立旧 CSV 仍按当时归档口径引用。缺少逐场景计时来源和统一软件环境的旧 CSV 只能作为历史记录。任何原始档案或变换后的性能分数均未覆盖。

EXP-0009 的 116000 步是训练内验证最优。120000 步是最后训练状态。历史 4000 步完整场景指标继续归属其原检查点。EXP-0011 A 组验证最优为 400 步，本轮固定预算对照解析至该组 1000 步最终状态。
