# ZonePick

ZonePick 是车载区域拾音科研实验平台。项目使用统一的数据划分和评价协议，从多麦克风混合语音提取左前（FL）、右前（FR）、左后（RL）、右后（RR）四路语音。

## 当前能力

- 使用 `small_v2` 等开发数据集训练和评测。各阵列从同一母阵列选取通道，沿用同一场景、划分和物理 M0 四区参考。
- Identity、DAS、MVDR 和四区 CNN 支持 8、6、4、3、2 MIC。SpatialNet-small 支持原生 8 MIC 和 6 MIC，参数量分别为 1,589,688 和 1,587,768。六麦布局为 M0、M1、M2、M3、M4、M7。
- 在工作台配置训练、停止和续训，按实验组管理检查点，手动运行 CPU 试听或完整场景评测。评测保留逐场景、逐座区结果，支持 8／6 MIC 条件下的配对分析。两组可针对各自的检查点在同一范围的训练场景上分别拟合固定增益。
- [EXP-0011](experiments/neural/R-4ba6f8e2348e40c9baa5822345f8dd6f_research/README.md) 已结项。[EXP-0012「6 麦四区拾音基线」](docs/PRD.md#exp-0012-预定方案6-麦四区拾音基线) 的原生六麦与工作台适配已完成。正式训练由实验负责人从工作台启动。

## 启动科研工作台

在项目根目录使用已配置的 Conda `zxw` 环境。

```bash
conda run --no-capture-output -n zxw python main.py
```

工作台默认在 `http://127.0.0.1:8022/` 提供服务，TensorBoard 默认使用 6006。使用 VS Code Remote-SSH 时，转发远端 8022 后从本地浏览器打开工作台。需要 TensorBoard 时再转发 6006。可用 `--no-tensorboard` 仅启动 Web。

启动器复用同项目、同提交的服务。版本或端口冲突时，查看启动日志或 `/api/v2/health` 核对运行身份。Ctrl+C 关闭本次启动的服务。启动工作台后，数据生成、训练、推理和批量评测仍需显式触发。

工作台支持 Ctrl+K（macOS 可用 ⌘K）搜索 EXP、模型、任务、数据版本或完整场景编号。右上角「外观」可调整主题、强调色、玻璃、侧栏、密度和动效，偏好保存在当前浏览器。

| 页面 | 用途 |
| --- | --- |
| 科研实验 | 配置实验组，查阅训练、评测、跨实验统计和科研档案 |
| 模型训练 | 核对实际配置、阵列和参数量，启动或续训 |
| 模型库 | 查找检查点、实际步数、保存角色和固定增益配置 |
| 科研评测 | 保存场景范围，运行单检查点或批量对照，查看四区指标与逐场景结果 |
| 场景试听 | 查看实际车厢坐标，以四区卡片试听混合、参考和 CPU 输出，分析同一场景的 A/B 波形与频谱 |
| 项目总览、数据集管理、运行环境 | 查看进度、数据版本和资源状态 |

完整操作见 [工作台指南](docs/B18-GUIDE.md) 和 [8／6 MIC 对照步骤](docs/DEVELOPMENT.md#86-mic-四区基线操作)。

## 本地数据与命令行

按 [数据集说明](docs/DATASETS.md) 准备原始数据和本地索引。可将 `configs/datasets.example.yaml` 复制到 Git 忽略的 `configs/local/datasets.yaml`，再填写本机路径。以下命令从仓库根目录执行。

```bash
conda run -n zxw env PYTHONPATH=src python -m zonepick datasets
conda run -n zxw env PYTHONPATH=src python -m zonepick geometry
conda run -n zxw env NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  PYTHONPATH=src:data/cache/pytest-runtime python -m pytest -q
```

旧版单区配置示例仍可通过 `python -m zonepick run --config configs/scenarios/free_field.json` 使用，网页调试入口为 `/legacy`。命令行需在项目环境下设置 `PYTHONPATH=src`。

## 项目文档

| 内容 | 入口 |
| --- | --- |
| 项目约束与研究计划 | [AGENTS.md](AGENTS.md)、[项目章程](docs/PROJECT_CHARTER.md)、[PRD](docs/PRD.md) |
| 架构、环境与评测协议 | [技术架构](docs/ARCHITECTURE.md)、[开发环境](docs/ENVIRONMENT.md)、[评测协议](docs/EVALUATION.md) |
| 正式实验 | [实验档案](experiments/README.md)、[实验索引](experiments/INDEX.csv) |
| 开发记录 | [审计记录](docs/AUDIT.md) |

技术决策、变更和常规验收集中记录在 `docs/AUDIT.md`。数据、权重、配置中的本机路径和完整运行产物保存在本地。Git 只同步获准公开的代码、配置、文档和正式档案。

### EXP 工作台

打开「科研实验」并选择实验。标签页支持方向键和直接链接，旧评测路由继续使用同一份详情。实验组默认显示卡片，可切换表格、复制配置和比较差异。EXP-0012 的八麦基线与原生六麦对照使用独立组，复制配置后先核对差异再保存。开始训练、推理和评测均需主动操作。

正式评测历史可调整四个核心指标及显示精度。逐场景明细支持按座区和编号筛选、跨页数值排序、全屏、复制单值或整行、本页 JSON。每页 30 行，缺失值始终排在有效数字之后。显示精度不改变原始归档。

在「分析与结论」选择已归档的评测修订，设置基准、指标和联合场景筛选，再点击「计算分析」。配对需通过参考协议和共同场景分片校验，统计先汇总同一场景的有效座区。训练条件待核验的归档比较标为探索性。图表可调整坐标、分组和论文外观，导出 3 倍分辨率 PNG、SVG、PDF、原始 CSV 和可复用配置。失败案例可收藏、归档、关联当前研究假设，并进入对应座区试听。对比方案与案例备注保存在本地工作台状态。

### 四区试听

在「场景试听」选择数据版本、场景和 A 阵列。在车厢图选取目标区、麦克风或说话人，也可测量两个对象的平面与三维距离。配对试听可选择不同模型、检查点及 B 阵列，共用同一个场景和播放时间轴。「读取 B 输出」查看现有缓存，缺失输出时用独立按钮执行单场景 CPU 推理。

播放器默认按原始增益播放，支持共同增益、RMS 响度匹配、手动增益和峰值保护。实际增益与实时电平在各轨显示。波形、STFT、Mel、平均频谱功率、残差和叠加使用原始浮点样本。试听增益不会改变下载 WAV、评测结果或归档。
