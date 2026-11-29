# SpatialNet-small CPU 通路验证

固定上游 NBSS cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e，TASLP DOI 10.1109/TASLP.2024.3357036。适配 8 MIC 与四区 M0 混响参考。2048 点真实 Pilot V2 输入与标签通过四区前向、负 SI-SDR 加尺度敏感损失、反向有限梯度、STFT 往返及检查点重载。权重随机初始化。未训练诊断试听与正式检查点选择相互隔离。

另在同一数据集通过现有训练 CLI 执行一次 0.128 秒片段的 CPU 优化步和检查点重载。此步骤只检查工程通路，本档案的诊断模型本身为 0 步。没有 GPU 执行，也没有训练性能结论。

复现：PYTHONPATH=src CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python scripts/verify_development_v2.py spatialnet data/scenes/pilot_v2。
