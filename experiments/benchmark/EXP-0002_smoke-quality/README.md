# Smoke 四区开发数据质量

验证真实中英语音、四区鞋盒 RIR、独立录音级噪声划分及同场五档阵列派生。数据为 smoke_v1，使用 80/10/10 划分，每场 6 秒、16 kHz、四名说话人，按统一索引从 10 通道主观测取各布局。保存物理 M0 的四路混响分量。场景峰值保护统一作用于观察和参考。

输出 100 场景，中文 33、英文 45、中英混合 22。说话人、语音相对路径及噪声录音的跨集合交集均为 0。计算域最大 SNR 误差为 3.55e-15 dB。分片共 537,781,968 字节，4 worker 下 17.80 秒、5.62 场景/秒。

这是开发质量检查。Smoke 默认与 Pilot 共用资源划分，前者包含于后者的场景序列。复现命令为 `PYTHONPATH=src python -m zonepick generate --version smoke_v1 --output data/scenes/smoke_v1 --counts 80 10 10 --workers 4`。
