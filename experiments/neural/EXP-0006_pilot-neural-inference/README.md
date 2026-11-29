# Pilot 恢复后 CNN 的四区推理验证

使用 EXP-0005 恢复至第 16 步的 8 MIC CNN，在 pilot_v1 验证集前 8 个场景读取公开观测，统一输出四区并按物理 M0 混响参考打分。Identity、DAS 和几何 MVDR 使用同一批事件和参考。该子集与小步数用于确认推理和评价接口。

四种算法共产生 128 个评分行，失败 0。完整逐场景、逐区及汇总分数随本运行归档。小验证子集用于功能和数值诊断。

使用 EXP-0005 元数据定位检查点并核对 SHA-256。执行 `PYTHONPATH=src python -m zonepick evaluate data/scenes/pilot_v1 --split val --mic-counts 8 --limit 8 --checkpoint <checkpoint>`。

CNN 在这个验证子集上的平均 SI-SDR 为 −25.43 dB，SI-SDRi 为 −15.90 dB。同条件 Identity 为 −9.53 dB。性能值反映本次短训练下的初始输出。
