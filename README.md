# ZonePick

ZonePick 是车载区域拾音科研实验平台。项目建设统一数据集和评测体系，从多麦克风混合语音提取 FL、FR、RL、RR 四路固定区域语音，并比较 8、6、4、3、2 麦克风配置。

## 核心功能规划

- 仿真多说话人声学场景，支持配置声源位置和麦克风阵列。
- 支持固定区域和自定义目标区域。
- 在统一输入和评价条件下比较传统阵列信号处理、神经网络与传统算法结合、纯神经网络三条路线。
- 通过网页配置和查看场景，试听处理前后的音频，查看波形、频谱和实验指标。
- 管理实验配置、模型版本和评价结果，支持复现与性能对比。

## 技术架构

项目拟采用 Python `src` 布局和模块化单体架构。音频、声学仿真与区域模块提供多通道观测和空间条件，三类算法通过统一接口输出增强语音。应用层组织仿真、推理与评价，供命令行和网页复用。训练模块负责数据加载、损失计算和模型检查点。详见[技术架构](docs/ARCHITECTURE.md)。

## 开发环境

当前在 Remote-SSH 服务器的 Conda `zxw` 环境验证。解释器、依赖与历史 WSL2 环境见 [开发环境](docs/ENVIRONMENT.md)。

## 当前开发状态

v0.1-A 已提供 WSL2 CPU 命令行闭环，v0.1-B 已提供最小网页可视化。可以使用两段真实语音，生成自由场或固定测点 RIR 的多通道混合，按二维圆形区域执行频域 DAS，并保存 WAV、配置和 SI-SDR。支持 dEchorate 固定阵列与 McVAMPIRE 固定口部测点。网页可运行预设场景、修改区域圆心/半径/指向高度，查看二维位置图、波形、试听和 SI-SDR。CAVEMOVE 目前用于数据清点，场景适配留待后续。

## 启动科研工作台

在 VS Code 选择 Conda `zxw` 解释器并运行 `main.py`，或直接执行：

```bash
python main.py
```

工作台默认监听 `127.0.0.1:8022`，TensorBoard 使用 `127.0.0.1:6006`。VS Code Remote-SSH 的端口面板将远端 8022 转发到本地 8022，然后打开 `http://127.0.0.1:8022/`。需要 TensorBoard 时再转发 6006。使用终端 SSH 时，可在现有连接命令中加入 `-L 8022:127.0.0.1:8022 -L 6006:127.0.0.1:6006`。

默认入口会复用同项目、同提交的 8022 服务。有版本冲突或其他服务占用时，启动器报告冲突并退出。访问 `/api/v2/health` 或查看启动日志可核对实际提交、PID、工作目录、端口和配置来源。入口从脚本位置定位仓库，无需设置 `PYTHONPATH`。特殊调试可通过 `--port` 指定端口，或使用 `configs/local/app.json` 覆盖公开配置。正常科研使用默认 8022。可用 `--no-tensorboard` 仅启动 Web。Ctrl+C 关闭本次启动的服务。

六页工作台包含总览、场景试听、实验评测、模型训练、数据集和系统。打开**模型训练**，选择 GPU Smoke、Pilot 或 Small，确认数据集、阵列、步数和时间预算后点击**开始训练**。可在页面停止、续训、查看日志并按需保存正式实验。单场景推理和验证评测通过用户操作触发，使用 CPU。旧版单区调试位于 `/legacy`，数据生成继续由独立 CLI 负责。详见[训练工作台操作指南](docs/ENVIRONMENT.md#b11-训练工作台)。

在**场景试听**中，可点击车厢图上的蓝色麦克风或右侧下拉框切换原始混合通道。橙环跟随试听通道，播放器尽量保留播放位置。勾选**显示全部麦克风**可查看灰点的物理编号。`Ref` 表示四区评价参考。2 MIC 仍以公共 M0 评分，阵列原生参考为 M9。

### 独立命令行

从仓库根目录执行。使用已有 Conda `zxw` 环境，通过 `PYTHONPATH=src` 运行。配置查找及数据状态见[数据集](docs/DATASETS.md)。

```bash
conda run -n zxw env PYTHONPATH=src python -m zonepick datasets
conda run -n zxw env PYTHONPATH=src python -m zonepick serve
conda run -n zxw env PYTHONPATH=src python -m zonepick run --config configs/scenarios/free_field.json
conda run -n zxw env PYTHONPATH=src python -m zonepick run --config configs/scenarios/dechorate.json
conda run -n zxw env PYTHONPATH=src python -m zonepick run --config configs/scenarios/mcvampire.json
conda run -n zxw env NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  PYTHONPATH=src:data/cache/pytest-runtime python -m pytest -q
```

- 可复制 `configs/datasets.example.yaml` 到 Git 忽略的 `configs/local/datasets.yaml`，按需修改路径。示例指向项目内 `data/raw/`（本机已放好 LibriSpeech、AISHELL-3、DNS 噪声/RIRS），也可用 `--datasets` 指定配置。
- `python -m zonepick serve` 可独立启动同一 Web 服务，可用 `--host`、`--port`、`--output-root` 调整。
- 场景使用 16 kHz，将声源水平投影到闭合圆。带参考模式目前要求恰好一个区内声源。`region.center` 和 `steering_height` 构成 DAS 指向，`channels` 同步选择波形与几何，`reference_channel` 指所选通道内的索引。固定配置使用明确的文件与裁剪位置，种子随配置保存，当前流程无需抽样。
- 输出位于 `runs/<run_id>/`，包含混合、未增强参考通道、增强音频和独立目标及干扰 WAV，以及 `scenario.json` 与 `metrics.json`。运行记录包含解析后的配置、依赖版本和本地源码版本状态。SI-SDR 以参考麦克风处的独立混响目标为参考，去均值后在同一时间轴比较。自由场采用直接传播与距离衰减，实测 RIR 只用于对应测点。
- 对已有多通道录音，可在 JSON 中设置 `"backend": "recording"`，并提供 `input_wav`、`sample_rate`、按 WAV 通道排列的 `microphones` 和同样的区域参数。无需数据集或逐源参考，SI-SDR 输出为 `null`。
- DAS 暂无定位、跟踪或混响补偿。指向误差、窗边缘和空间混响可能影响输出，单个场景的指标变化不能代表总体改进。

本地 WSL2 CPU 冒烟实验复用了同两段 2 秒 LibriSpeech 音频。下表为仓库预设的单次结果，车内预设用实测 RIR 合成混合语音。

| 预设 | 通道数 | 参考麦克风 SI-SDR（dB） | DAS SI-SDR（dB） |
| --- | --- | --- | --- |
| 自由场 | 5 | −0.38 | 0.30 |
| dEchorate | 5 | −1.31 | −1.15 |
| McVAMPIRE | 14 | 10.23 | −3.12 |

## 项目文档

- [项目章程](docs/PROJECT_CHARTER.md)
- [产品需求文档](docs/PRD.md)
- [技术架构](docs/ARCHITECTURE.md)
- [开发环境](docs/ENVIRONMENT.md)
- [数据集](docs/DATASETS.md)
- [项目审计与开发记录](docs/AUDIT.md)
- [四区评测协议](docs/EVALUATION.md)

## 公平评测工作台（实验性）

工作台把"造输入、隔离真值、统一评分、多算法对比"固定下来，便于只改算法就做公平比较：

- **插件接口**：`zonepick.algorithms` 提供类式 `Algorithm.load()/enhance()` 接口。算法只能看到 `AlgorithmInput`（多通道混合、采样率、公开阵列几何、用户区域），看不到真实声源位置、干净目标、干扰或理想掩码，结构测试守护白名单。已注册 `das`（频域几何 DAS）、`mvdr`（几何导向矢量 MVDR：区域指向 + 从混合估计噪声协方差求权，可配 n_fft/diagonal_load/cov_estimate=sample 或 speech_absence；显式指定旧版对照时默认选用 das 与 mvdr）和 `identity`（未处理基线）；纯神经网络可用同一接口预留 `load()` 加载权重、`enhance()` 推理。Oracle 诊断插件需显式导入并打 `kind="oracle"`，不参与正常排名。
- **丰富指标**：每次对比输出 SI-SDR、相对未处理基线的 ΔSI-SDR、BSS 风格 SDR/SIR/SAR、实时因子 RTF，以及可选 STOI/PESQ 接口（需另装依赖）。指标函数有独立单元测试锁定口径。
- **真实复杂噪声**：`NoiseConfig` 支持本地 17 组环境录音、McVAMPIRE 行驶噪声和显式配置的 UrbanSound8K。多源叠加后按参考通道统一标定总 SNR。实测模式校验通道映射，扩散模式记录仿真来源。
- **参数化数据划分**：`python -m zonepick split --root <数据根> --output <manifest.json> --train-ratio ... --val-ratio ... --test-ratio ... --seed ...` 生成按说话人/会话分组隔离的 train/val/test 冻结 manifest，比例与种子都是参数，测试条目不进入训练命名空间。

```bash
conda run -n zxw env PYTHONPATH=src python -m zonepick compare \
  --config configs/scenarios/free_field.json --algorithms das --noise \
  --output-root runs/compare
conda run -n zxw env PYTHONPATH=src python -m zonepick split \
  --root /root/zxw/ZonePick/data/raw/LibriSpeech/LibriSpeech \
  --output runs/splits/librispeech.json --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15
```

`compare` 只准备一次场景，让所有算法处理逐样本相同的混合，再统一评分；每个算法的结果、指标和含数据路径/种子的 manifest 写入独立目录。注意：评测用的说话人与场景应通过划分 manifest 与神经网络训练集隔离，避免评价不公平。

## 后续计划

1. 扩大 v0.1-A 的固定场景验证，确认评价口径和验收条件。
2. 在统一输入与公平评价下扩充传统算法基线，并预留神经网络插件接口。
3. ~~接入网页场景交互、音频试听和结果可视化。~~（v0.1-B 已实现最小版本）
4. 用参数化划分与多类型噪声场景集做可复现的对照实验和消融分析。

## 四区 Benchmark 基础

B01 提供暂定车厢几何、FL/FR/RL/RR 标签、五种阵列和 1–5 人场景构建接口。运行 `PYTHONPATH=src python -m zonepick geometry` 查看统一配置，或访问本地网页服务的 `/api/geometry/car`。运行 `PYTHONPATH=src python -m zonepick datasets` 抽查本地数据。

`main.py` 默认保留独立运行目录，`--keep` 仍可使用。`--temporary` 在退出时只清理本次创建的临时目录。正式数据生成、训练和批量评测遵循 [路线图](docs/PRD.md)。

## 四区开发基准

在 `zxw` 环境下从项目根目录运行，使用 `PYTHONPATH=src`。先使用 `python -m zonepick index-resources` 建立本地索引，再生成开发数据并执行固定区域评测。

```sh
export PYTHONPATH=src
python -m zonepick generate --version smoke_v1 --output data/scenes/smoke_v1 --counts 80 10 10
python -m zonepick generate --version pilot_v1 --output data/scenes/pilot_v1 --counts 800 100 100
python -m zonepick evaluate data/scenes/pilot_v1 --workers 4
python -m zonepick train data/scenes/pilot_v1 --device cpu --steps 12
python main.py
```

网页服务的公开结果入口为 `/api/experiments`。验收结果与后续导出方法见 [实验档案](experiments/README.md)。

### 高质量开发数据 V2

在现有资源索引和 `zxw` 环境下可按版本生成，例如：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m zonepick generate --config configs/benchmark/pilot_v2.json \
  --output data/scenes/pilot_v2
```

V2 接入官方 SpatialNet-small 的 8 MIC 固定四区适配，可用 `zonepick train --model spatialnet_small` 选用。模型已完成 CPU 通路验证和单卡 GPU Smoke，Pilot 与 Small 可在训练页面主动启动。等获得单卡使用权限后，使用明确分配给本项目的物理 GPU，进程侧映射为 `cuda:0`。 [架构与上游版本](docs/ARCHITECTURE.md) · [V2 数据协议](docs/DATASETS.md)

### B16 工作台验收版本

- 在 **科研实验 → 实验组** 建立对照条件，配置数据、模型、阵列、L1 权重、随机种子和预训练来源。已有运行的组可以修改说明或复制配置。从组内的 **配置训练** 进入训练计划。
- **模型库** 从已有运行和档案读取检查点。可按实验、布局、损失权重等条件筛选，再进入验证集试听或预训练初始化。
- **场景试听** 默认使用验证集。A、B 两侧独立选择检查点。**实验评测 → 评测工作台 → 新建评测** 提供检查点与传统基线、同条件批量对照及仅传统算法。
- 完整验收范围和本地证据见 [B16 审计记录](docs/AUDIT.md#2026-12-04-b16-工作台验收)。
- **评测工作台** 的「记录」统一查看检查点评测、独立评测和训练阶段。评测可改名、归档或移至回收站，再从对应状态恢复。图表按记录提供算法、四区、同条件检查点或训练曲线，逐场景指标与修订可展开查看。

EXP-0011 的尺度恢复、试听和评测操作见 [评测说明](docs/EVALUATION.md#exp-0011-尺度恢复与评测方案)。在包含原四组的本地工作区，可运行 `PYTHONPATH=src python scripts/configure_exp0011.py` 登记冻结配置与评测方案。该命令只登记研究计划。

实验内部编号、路径与展示信息见 [实验索引](experiments/INDEX.csv) 和 [科研目录](experiments/catalog.json)。EXP-0011 已结项，首轮 32 场景、追加 128 场景和 B 组增益对照见[正式科研档案](experiments/neural/R-4ba6f8e2348e40c9baa5822345f8dd6f_research/README.md)。

## 科研工作台

查看 [工作台操作指南](docs/B18-GUIDE.md) 和 [模型与评测架构](docs/ARCHITECTURE.md#完整模型与独立推理方案)。
