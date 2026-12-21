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

Web V2.0 由 Python 服务直接加载本地 ES Modules。VS Code Remote-SSH 用户选择 `zxw` 解释器并运行仓库的 `main.py`，将远端 Web 8022 和 TensorBoard 6006 转发至本机同号端口。远程无图形会话时自动打开浏览器保持关闭。浏览器回归脚本 `tests/web_v2.cjs` 使用带 Chromium 的 Playwright 环境。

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

## B11 训练工作台

使用 Conda `zxw` 运行 `python main.py`。通过本机或 Remote-SSH 转发打开启动日志列出的 Web 地址，再进入「模型训练」。默认是 `http://127.0.0.1:8022/training`。终端 SSH 可使用 `-L 8022:127.0.0.1:8022`，需要 TensorBoard 时追加 `-L 6006:127.0.0.1:6006`。训练和存储操作从本机工作台发起。页面刷新、关闭浏览器或重启工作台时，独立训练进程继续运行。

1. **配置与启动**。在「模型训练」选择 Pilot、Small 或 GPU Smoke 预设，再按需要修改参数。SpatialNet-small 提供原生 8／6 MIC，四区 CNN 提供 8/6/4/3/2 MIC。Pilot 预设为 100 步、100 个固定验证场景、300 秒。Small 为 1000 步、128 个固定验证场景、6200 秒。两者用 batch 2、4 秒、4 个 worker、学习率 0.001、种子 42 和 BF16 自动混合精度。页面显示实际数据容量、每 Epoch 步数和计划样本数。参数可以保存为本地预设。
2. **核对资源**。提交 CUDA 训练时，后端重新检查所选物理 GPU 的 PCI 地址、UUID 和占用。获准卡忙时等待空闲。选择 CPU 时关闭 AMP，可用少量步数和较短片段检查通路。训练开始后，查看实测 Loss、SI-SDR、空区功率、梯度范数、显存及吞吐。TensorBoard 仍通过 6006 访问。
3. **停止和继续**。选择运行并点「安全停止」，等待当前更新及检查点写入。点「载入续训配置」，保持模型、数据划分及关键参数，再填写本次新增步数。累计 Epoch 上限计入检查点中已完成的轮次和当前轮次的样本进度。达到新增步数、累计 Epoch 或时间预算之一即停止。默认保留 `latest.pt` 和 `best.pt`。按需设置保留最近 N 个或每隔指定累计步数长期保留。
4. **试听与评测**。待处理训练可以直接打开最佳权重的验证场景，也可在页面启动 CPU 验证评测。评测按同一批 M0 参考场景比较 Identity、DAS、MVDR 和当前模型。按需启用 STOI/PESQ。Scene Explorer 可播放混合、目标和估计，或下载相应 WAV。
5. **保存实验**。运行结束进入「待处理」。可以稍后决定，也可填写标题、目的、类别和备注后正式归档。配置、版本和实际指标是基础材料。权重、图表、逐场景评测、验证试听及完整日志按选项保存。实验编号在保存时分配。选中的固定权重保存在 Git 忽略目录并记录 SHA-256。试听和完整日志保存在本地，可从实验详情下载。
6. **清理存储**。系统页先读取占用、历史引用和重复图表或试听。缓存保留期和容量上限默认 7 天和 5 GiB。确认清理前先查看文件和预计释放空间。待处理结果可单独丢弃。未引用且满足安全检查的历史权重可以逐个选择后确认删除。权重需要重新训练才能生成，建议先核对用途。

配置命令可以从训练页面复制。使用 JSON 文件也能启动同一管理入口，参数字段与网页一致。

```bash
PYTHONPATH=src python -m zonepick train-config settings.json
```

旧 `python -m zonepick train` 入口仍可直接运行。可用 `--lr`、`--lr-decay`、`--seed`、`--epochs`、`--keep-recent` 和 `--keep-every`。单进程 CUDA CLI 与网页共享设备互斥和 UUID 核对。SpatialNet 在完整 epoch 后调整学习率，CNN 保留按更新步衰减的行为。

### B12 查看与保存连续训练

打开「模型训练」，在「连续训练系列」选择 `2026-12-02_SpatialNet-small_8MIC_PilotV2`。展开 Stage 01（0–100 步）和 Stage 02（100–400 步），核对累计指标、父检查点、最佳与最新权重。历史选择器随「训练用途」在科研训练和开发测试之间切换。400 步阶段已归入 EXP-0016。在「本地运行」选中它，可使用「验证场景试听」「查看 / 更新实验评测」或「载入续训配置」。载入续训配置后会从 latest 读取累计步数，实际启动仍由用户操作。

### B13 在实验内评测和补充指标

打开「科研评测」中的 EXP-0016，或在「模型训练」展开对应训练系列。选择阶段与最佳/最新权重、验证集或测试集，填写起始场景序号和场景上限。表格会显示已有评测范围、该范围的指标、缺失指标及同条件阶段比较。选择 STOI/PESQ 后点击「评测 / 补充缺失指标」。相同条件及已完成指标直接复用。点击「重新评测」可创建一条独立修订。逐场景明细显示指标状态、运行来源及 CPU 计时。运行结束自动刷新，任务状态收纳在实验的「后台任务」。

第一阶段仍由用户决定是否正式保存。后续正常续训自动追加到同一实验。已归档阶段可在本地运行中选择「保存可选附件」。清理预测数组可继续使用系统页的缓存保留期与空间上限。

### B14 长训练恢复入口

工作台「重新发布 / 恢复归档」从当前运行的 `training_complete.json` 和 `training_history.csv` 重建公开包，然后按父阶段摘要自动追加正式实验。完整证据保留在 Git 忽略的 `runs/` 和 `checkpoints/`。原始明细接口 `GET /api/v2/training-history` 支持 `id`、`start`、`end`、`offset` 和 `limit`，步数范围含端点。省略 `offset` 返回所选范围的最后一页。归档恢复不需要原 GPU 环境，本次实测使用原训练环境 `zxw` 在 CPU 上加载和验证。

### 工作台版本与 GPU 授权

默认地址为 `127.0.0.1:8022`。VS Code 的「运行 Python 文件」、`python main.py` 和 `python -m zonepick serve` 使用同一启动器。启动器按项目身份、版本标识和完整 Git 提交复用服务。发现旧版或端口冲突时会报告并退出，维护者可在核对训练、评测和队列后更新原服务。启动日志和 `/api/v2/health` 提供实际运行身份和配置来源。`--port` 保留给显式调试。

Web 与 CLI 从 `configs/local/gpu.json` 读取本机放行列表，格式为 `{"allowed":[{"uuid":"GPU-…","bus":"00000000:xx:yy.z"}]}`。本机登记已获用户授权的物理 GPU 0 和 GPU 1。训练设备可选 GPU 0、GPU 1 或 CPU。未配置或身份不匹配时 GPU 保持不可选，CPU 可用。界面显示物理编号。启动以 UUID 隔离单张 GPU，训练进程内校验逻辑 CUDA 0 的 UUID 和 PCI 地址，同时持有项目级 GPU 训练锁与该卡的资源锁。Web、`train-config` 和 `train` 共用这些锁。设备空闲检测与授权分别校验。

实验评测按钮下方显示已提交任务的实际范围、完成场景、算法、阶段和预计剩余时间。场景上限输入框用于编辑下一次评测，历史结果在后台任务完成时自动更新。旧版任务若未写进度快照，页面仍显示已保存的实际范围和任务状态。

### 回归测试

在 `zxw` 环境从仓库根目录运行 Python 和 Node 回归。Pytest 的临时目录可用 `--basetemp` 指向一次性的空目录。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  PYTHONPATH=src:data/cache/pytest-runtime python -m pytest -q
node --test tests/test_*.cjs
```

Playwright 需要本机可解析的 Node 模块、兼容的 Chromium 和中文字体。用独立端口启动 `python main.py --port 18768 --no-tensorboard`，然后在另一终端运行只读烟测。

```bash
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export ZONEPICK_URL=http://127.0.0.1:18768
node tests/workbench_shell.cjs
node tests/workbench_metrics.cjs
node tests/experiment_workbench_browser.cjs
```

训练与流程浏览器脚本自行建立隔离 CPU 工作区。场景实验室脚本复用已有素材和生成版本，探索输出写入临时目录。CLI 预训练初始化使用 `--warm-start` 和 `--source-sha256`。SpatialNet 的 `--l1-weight` 默认值为 0.1。历次验收见 [审计记录](AUDIT.md)。
