# B10-B SpatialNet-small 单卡冒烟

Pilot V2 的 8 MIC 物理 M0 参考，四区顺序为 FL、FR、RL、RR。使用固定 4 秒片段、种子 42、Adam 0.001、完整 epoch 后乘 0.99、梯度裁剪 5.0、BF16 自动混合精度。主架构为 NBSS commit `cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e` 的 SpatialNet-small，参数量 1,589,688。

- CUDA 逻辑 0 对应 RTX 3090 `81:00.0`，设备 UUID 为 `GPU-7f040569-721e-9aa7-4212-bac3dbad1823`。PyTorch 2.11.0+cu128，驱动 595.104.02。
- 首次尝试在分层读取无噪声场景的空 SNR 时退出，更新步数为零。修正后完成 8 次更新及 FP32 检查点重载逐值比较。首次尝试日志和第二次尝试的原始导出失败证据保留在本地。
- Batch 2、4 个读取 worker。PyTorch 分配峰值 9,194,818,048 B（8.56 GiB），记录耗时 35.58 秒，末 6 步中位耗时约 0.286 秒每步。首轮包含冷启动开销。
- 同一组 8 个验证场景，活跃区 SI-SDR 从 −30.00 到 −15.76 dB，SI-SDRi 从 −21.68 到 −7.44 dB。验证损失 30.02 到 15.78，空区输出均方功率从 0.004054 增至 0.008756。
- 独立诊断用 Pilot `train-000000` 的同一个裁剪，FL 和 RR 活跃，FR 和 RL 为空。30 步后活跃区 SI-SDR 从 −25.43 到 +10.08 dB，空区功率从 0.005386 降至 0.001203。两路目标投影增益为 −1.36 和 −1.52，存在极性反转及幅度偏差。该指标和固定样本学习现象属于通路诊断。
- Smoke 在提交 `6c972774a5656d33df45b29b357be7e6e109705d` 的 B10-B 开发工作树上运行。元数据保留该基线 SHA。初版发布统计使用了路径字段，更新步和重载已完成，随后仅修复公开标识并按归档规则封存原始指标。

复现命令在项目根目录的 zxw 环境执行。启动前核对指定设备空闲。

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-7f040569-721e-9aa7-4212-bac3dbad1823
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u -m zonepick train data/scenes/pilot_v2 --model spatialnet_small \
  --mic-count 8 --device cuda:0 --amp --batch-size 2 --workers 4 \
  --crop-seconds 4 --steps 8 --validation-samples 8 --validate-initial
python -u scripts/verify_spatialnet_overfit.py data/scenes/pilot_v2 runs/overfit-replay.csv --steps 30
```
