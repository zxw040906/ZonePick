# 6 麦四区拾音基线

## 实验目的

在同一 `small_v2` 划分、训练预算和物理 M0 混响参考下，比较原生六麦和八麦 SpatialNet-small 的四区拾音表现。首阶段两组各训练 1,000 步，配置、训练曲线和检查点标识见 [训练阶段](repetitions/)。

## 备注

两份首轮正式评测均使用各自第 1,000 步的阶段末检查点，覆盖相同的 `val-000000` 至 `val-000011` 场景。每份修订包含 Identity、DAS、MVDR 和 SpatialNet-small 的逐场景 FL、FR、RL、RR 指标及计时。

- [六麦正式评测，修订 1](evaluations/EVAL-a973edee432ba4c25b88d02e44d3c53b96561133e1b7dd444de34a9ab099b6c5/000001-2026-12-14_135138_SpatialNet-small_6MIC_small_v2_12val_c2a60a6b.json)
- [八麦正式评测，修订 1](evaluations/EVAL-02a8bbe08873e4abaecca11c87ba14d59e77c0f78f2e78dd82dceb6b5ba4d132/000001-2026-12-14_134821_SpatialNet-small_8MIC_small_v2_12val_7978fec5.json)
