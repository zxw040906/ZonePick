# ZonePick 开发环境

## Remote-SSH 服务器（2026-11-28）

| 项目 | 实测 |
| --- | --- |
| 操作系统 / Git | Ubuntu 20.04.6 LTS, Git 2.25.1 |
| Conda 环境 / Python | `zxw`, CPython 3.10.22，解释器位于该环境的 `bin/python` |
| 数值与音频 | NumPy 2.2.6, SciPy 1.15.3, SoundFile 0.14.0, h5py 3.16.0 |
| PyTorch / torchaudio | 2.11.0+cu128 / 2.11.0+cu128 |
| CUDA / GPU | PyTorch CUDA 12.8，检测可用，RTX 3090 × 2，每张 24576 MiB，驱动 595.104.02。查询时利用率为 0%。 |
| 科研可选依赖 | PyRoomAcoustics 0.10.1, TensorBoard 2.21.0, PESQ 0.0.4, pystoi 0.4.1，均可导入。 |
| 磁盘 | 数据解压前约 2.8 TiB 可用，解压及清理后可用 2,922,442,387,456 字节（约 2.66 TiB）。 |

`zxw` 初始缺少 pytest。本轮将 pytest 8.4.2 放入 Git 忽略的项目目录 `data/cache/pytest-runtime`。PDF 读取器 pypdf 7.2.0 同样放在项目缓存。测试及音频验证用 CPU，保留 Conda 环境及驱动版本。

```bash
conda activate zxw
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  PYTHONPATH=src:data/cache/pytest-runtime python -m pytest -q
```

pytest 已在项目解释器所在环境时，可只设 `PYTHONPATH=src`。本地工具缓存缺失时可用 `python -m pip install --target data/cache/pytest-runtime "pytest>=8,<9"`。依赖声明见 [pyproject.toml](../pyproject.toml)。

## 历史环境（2026-11-22，WSL2）

2026-11-22 在本地 WSL2 复核。当前检查终端激活的是 Conda `base`，默认 `python` 为 3.13.9。以下项目解释器、软件包及 PyTorch 检测结果均通过 `conda run -n pytorch` 获取。GPU 驱动信息来自 WSL2 内的 `nvidia-smi`。

| 项目 | 实测结果 |
| --- | --- |
| 系统 | Ubuntu 26.04 LTS，WSL2 |
| 开发工具 | VS Code 1.138.0，Conda 25.11.1，Git 2.53.0 |
| 项目环境 | 已有 Conda `pytorch` |
| Python | 3.9.25 |
| PyTorch | 2.0.1 |
| PyTorch CUDA build | 11.8 |
| `torch.cuda.is_available()` | `True` |
| `torch.backends.cudnn.version()` | 8700 |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU |
| 显存 | 4 GiB（`nvidia-smi` 显示 4096 MiB） |
| 驱动报告的 CUDA 支持版本 | 13.4 |

`torch.version.cuda` 表示 PyTorch 的构建版本。`nvidia-smi` 显示驱动报告的 CUDA 支持版本。本次终端的 PATH 未找到 `nvcc`，独立 CUDA Toolkit 安装情况仍待核实。

## 已确认的软件包

| 软件包 | 版本 |
| --- | --- |
| h5py | 3.14.0 |
| numpy | 1.24.4 |
| scipy | 1.13.1 |
| soundfile | 0.13.1 |
| torch | 2.0.1 |
| nara_wpe | 0.0.11 |
| tqdm | 4.70.1 |

上表是现有环境中已核实的部分包。ZonePick 的直接依赖、训练和网页的可选依赖及锁定策略随实现确认。

本次 `pip check` 再次报告 Triton 2.0.0 缺少 `cmake` 和 `lit`。此问题与 CUDA 可用性检查的结果分别记录，涉及 Triton 的实际工作流尚待验证。

## 开发方式与环境决策

在 VS Code 中通过 WSL 打开仓库，选择 Conda `pytorch` 的 Python 解释器，在 WSL 终端执行项目命令，并使用 Codex 协作开发。终端可以显式执行 `conda activate pytorch`，也可以保持当前环境并使用 `conda run -n pytorch`。Codex 云端可用于协作，正式运行和验证以本地 WSL2 及后续学校 GPU 服务器为准。

现阶段继续使用已有环境，保留当前 Python、PyTorch 和 CUDA 版本。现有版本已通过导入和 GPU 可用性检查，可以用于早期开发和小规模验证。遇到可复现的兼容问题、确需不兼容的新依赖，或学校服务器的软硬件条件要求迁移时，再评估独立环境。迁移前记录现有版本与结果，在候选环境核对依赖、GPU、基础音频流程及适用的推理和检查点兼容性，保留可回退的运行配置。

学校 GPU 服务器预计承担较大规模训练和批量实验。GPU 型号、驱动、可用的环境与调度方式、数据存储和访问条件均需在上机前核实。

## 验证命令

在 WSL 终端运行以下只读检查。首先确认终端的当前环境，再显式指定项目环境复核。

```bash
uname -r
cat /etc/os-release
printf '%s\n' "${CONDA_DEFAULT_ENV:-未激活}"
command -v python
python --version
conda --version
code --version
git --version
nvidia-smi
command -v nvcc
```

```bash
conda run -n pytorch python -B - <<'PY'
import sys
from importlib.metadata import version

import torch

print(sys.executable, sys.version)
for package in ("h5py", "numpy", "scipy", "soundfile", "torch", "nara_wpe", "tqdm", "triton"):
    print(package, version(package))
print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("cuDNN:", torch.backends.cudnn.version())
for index in range(torch.cuda.device_count()):
    gpu = torch.cuda.get_device_properties(index)
    print(gpu.name, gpu.total_memory, "bytes")
PY

conda run -n pytorch python -B -m pip check
```

核对 `sys.executable` 是否指向 `pytorch`，再比较版本和设备输出。`pip check` 当前预期会显式报告上述 Triton 依赖缺项，记录新增异常供后续排查。

本轮开发验证复用 `zxw` 中的 PyRoomAcoustics 0.10.1、Matplotlib 3.10.9 与 PyTorch 2.11.0+cu128。可选安装组为 `simulation`、`training` 和 `figures`。在已有依赖的环境使用 `PYTHONPATH=src` 即可运行。

双进程 Gloo 与 NCCL 入口均使用 `python -m torch.distributed.run --standalone --nproc-per-node=2 --module zonepick train <dataset> --device <cpu|cuda> --steps 2`。训练用 DistributedSampler，验证集按样本切分并归并损失，主进程独立保存检查点及 TensorBoard。DDP 检查点可用于推理，续训验证使用单进程检查点。

Web V2.0 由 Python 服务直接加载本地 ES Modules。VS Code Remote-SSH 用户选择 `zxw` 解释器并运行仓库的 `main.py`，将 Web 8000 和 TensorBoard 6006 转发至本机。远程无图形会话时自动打开浏览器保持关闭。浏览器回归脚本 `tests/web_v2.cjs` 使用带 Chromium 的 Playwright 环境，截图写入 Git 忽略的 `runs/web-v2-acceptance/screenshots/`。

## B10-B 手动启动 SpatialNet-small

在项目根目录激活 `zxw`，再在同一终端配置单卡和日志目录。GPU 0 的 PCI 地址须为 `00000000:81:00.0`。以下命令将 CUDA 限定到核对过的设备 UUID。每次开跑前用 `check_b10_gpu` 复查，仅当显存接近空闲基线且利用率为 0 时继续。

```bash
conda activate zxw
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-7f040569-721e-9aa7-4212-bac3dbad1823
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export B10_LOG_DIR="runs/b10b-manual-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$B10_LOG_DIR"
check_b10_gpu() {
    local inventory
    inventory=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" \
        --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits) || return
    printf '%s\n' "$inventory"
    [[ "$inventory" =~ ^0,\ 00000000:81:00.0,\ ([0-9]+),\ 0$ ]] && (( BASH_REMATCH[1] <= 10 ))
}
b10_launch() {
    local session=$1 dataset=$2
    shift 2
    check_b10_gpu && screen -dmS "$session" -L -Logfile "$B10_LOG_DIR/$session.log" \
        "$(command -v python)" -u -m zonepick train "data/scenes/$dataset" \
        --model spatialnet_small --mic-count 8 --device cuda:0 --amp --batch-size 2 \
        --workers 4 --crop-seconds 4 --validation-interval 100 "$@"
}
```

启动独立 Pilot（100 步，固定验证集为全部 100 个 Pilot 验证场景）。用 `tail -F "$B10_LOG_DIR/zonepick-b10-pilot.log"` 查看输出。确认 Pilot 正常结束并检查固定验证集的 SI-SDRi、四区增益和空区功率，再启动 Small。

```bash
b10_launch zonepick-b10-pilot pilot_v2 \
    --steps 100 --validation-samples 100 --validate-initial --time-budget 300
```

Small 从种子 42 的新初始化开始。下列两段时间预算合计 6,500 秒，给启动和收尾留出余量。若沿用已开始的两小时 GPU 窗口，将 Small 的 `--time-budget` 下调至窗口剩余时间减去收尾余量。

```bash
b10_launch zonepick-b10-small small_v2 \
    --steps 1000 --validation-samples 128 --validate-initial --time-budget 6200
tail -F "$B10_LOG_DIR/zonepick-b10-small.log"
```

日志首行给出训练 run ID。各 run 的 CSV 和 TensorBoard 事件保存在 `runs/<run_id>/`，每 100 个累计更新步以及结束时刷新 `checkpoints/<run_id>/latest.pt`，并按最低固定验证 Loss 更新 best。可用 `screen -r zonepick-b10-small` 接入，按 Ctrl+A 再按 D 脱离。用 `cat runs/<run_id>/progress.json` 核对该 run 的 PID 和进度后，对训练 PID 发 `kill -TERM <PID>`，等待验证和检查点写完。另一个终端运行 `python main.py` 可查看 Web 和 TensorBoard。

`--steps` 始终表示本次新增更新步。例如 Small 已完成 400 步时，以下命令最多新增 600 步，验证配置保持为 128 个场景。按实际剩余授权时间填写 `REMAINING_SECONDS`。

```bash
b10_launch zonepick-b10-resume small_v2 \
    --steps 600 --validation-samples 128 --time-budget "$REMAINING_SECONDS" \
    --resume checkpoints/<small_run_id>/latest.pt
```

训练结束后，从日志读取 `best_checkpoint` 和发布目录 `run`。先在 CPU 用完整场景对同一批 Small 验证事件比较 Identity、DAS、MVDR 与模型，再按已有归档机制发布训练和评测。以下用 128 个完整验证场景，评测入口选取验证划分的前 128 个事件。感知指标依赖本机 `pystoi` 和 `pesq`，安装满足时可加 `--perceptual`。

```bash
CUDA_VISIBLE_DEVICES='' python -m zonepick evaluate data/scenes/small_v2 \
    --split val --limit 128 --mic-counts 8 --workers 4 --checkpoint "$BEST_CHECKPOINT"

python -m zonepick experiment export "$TRAIN_PUBLICATION" \
    --category neural/spatialnet --slug spatialnet-small-v2-training --figures
```

将上面的变量设为实际日志路径。Pilot 训练用独立实验编号和 `spatialnet-pilot-v2-training`。评测也可单独用 `comparisons` 分类导出。训练归档后，Scene Explorer 选 Small V2、val、8 MIC、SpatialNet-small 和最佳检查点。在同一场景对照混合、四区参考与四区估计。现有 Web PCM 渲染统一增益为 0.25。
