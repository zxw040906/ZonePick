# ZonePick 实验档案

[INDEX.csv](INDEX.csv) 每个科研问题保留一条实验记录，编号按首次归档分配。实验目录下的 `README.md` 记录研究问题、目的、对照、数据版本、配置、实际结果、异常和复现命令。每次执行的公开元数据和指标保存在 `repetitions/<run_id>/`，相同配置的重复训练也使用独立 run_id。

| 分类 | 归档内容 |
| --- | --- |
| benchmark | Smoke、Pilot、数据质量、RIR 和评价协议验证 |
| classical/identity、classical/das、classical/mvdr | 单一传统算法 |
| hybrid | 混合信号处理与神经网络 |
| neural | 纯神经网络 |
| comparisons | 跨算法及跨 MIC 对照 |
| ablation | 模块、特征、损失与训练策略 |
| generalization | 未见说话人、噪声、车型、阵列与实测声学 |
| efficiency | 参数、计算量、时延、RTF 与资源开销 |

Smoke 和 Pilot 归档须标记为开发验证。可用实验状态包括 planned、running、completed、failed、invalidated。导出已结束的运行时自动登记 completed 或 failed，计划和运行状态可由项目维护者登记。失败、负向和失效证据保留。

## 导出

从本地运行的公开结果包发布。各生产者应直接生成解析后的 `config.json`、`metadata.json` 及适用的指标文件。现有旧工作台运行清单格式与此不同，需先显式提取公开字段。

```sh
python -m zonepick experiment seal runs/<run-id>/publication
python -m zonepick experiment export runs/<run-id>/publication --category benchmark --slug pilot-quality --note runs/<run-id>/review.md --figures
python -m zonepick experiment export runs/<repeat-id>/publication --category benchmark --slug pilot-quality --experiment-id EXP-0001
python -m zonepick experiment invalidate EXP-0001 runs/<run-id>/invalidation.md
```

元数据字段为 `run_id, date, code_commit, dataset_version, split_hash, evaluation_protocol, mic_counts, algorithms, model, checkpoint, seed, environment, training_steps, splits, status, development_validation`。Git SHA 使用完整提交号。划分和检查点使用 SHA-256，检查点描述为 `{"id":"...","sha256":"..."}`。与运行无关的划分、检查点、种子及训练步数可用 null，模型、算法和数据集合可用空对象。软件与硬件环境采用版本或公开设备 ID。配置和结构化结果采用公开标识及有限数值，文字分析放入经过审阅的 Markdown。逐场景表仅使用不含源身份信息的场景 ID。

支持 `summary.csv`、`per_zone_metrics.csv`、`per_scene_metrics.csv`、`training_history.csv`、`statistics.json` 和 `crosstalk_matrix.json`。每个输入文件上限 5 MiB。大规模逐场景结果应保留完整本地表，由生产者发布覆盖范围和聚合统计，并在实验说明中注明。发布前核对公开包与原始证据的对应关系，确认不存在隐私信息。

图表由归档指标生成。汇总表使用 `algorithm, mic_count, snr_db, condition, si_sdr_db, si_sdri_db, rtf, parameters, macs` 中适用的列，逐区表使用 `zone` 及对应指标，训练历史用 `step, split, loss` 或 `train_loss, val_loss`。串扰 JSON 用公开条件名索引，每个条件填写 `metric` 和按 FL、FR、RL、RR 排列的四行四列 `values`。使用 `python -m zonepick experiment figures <归档的运行目录>` 重绘 PNG 和 SVG。

原始数据、音频、权重、TensorBoard 事件、RIR、私有配置和凭据均留在本地。GitHub 同步范围仅含受审阅的公开档案、代码和文档。

## 档案范围与连续训练

实验索引的 `visibility` 字段区分正式科研档案（`research`）与[开发验证](DEVELOPMENT.md)（`development`）。工作台首次打开实验页时展示正式科研档案。旧开发实验仍可按原编号打开及下载指标。历史编号继续占用原编号序列。

续训以真实累计步数与父检查点 SHA-256 建立阶段关系。训练系列在本地运行完成后即可预览。保存时可将续训阶段追加到上一已归档阶段的实验编号，每阶段仍有独立的 `run_id`、配置、指标、选存权重与阶段说明。若上一阶段尚待归档，先保存上一阶段再确认追加。

正式系列的后续连续阶段现可自动追加。实验内评测及指标补算进入 `evaluations/` 的不可覆盖修订，索引仍按研究问题分配编号。评测身份与历史导入约定见 [评测协议](../docs/EVALUATION.md#b13-评测身份补算和计时)。

训练历史格式 v2 在 `statistics.json.training_history` 中声明来源 SHA-256、原始数据行数及统计窗口。公开 CSV 中的 `record_kind=observed` 对应实际记录，`record_kind=window_mean` 与 `split=train_mean` 表示算术窗口均值。验证节点全部保留，完整逐步文件存放在 `runs/<run-id>/training_history.csv`。旧实验表按原格式读取。

### 正式科研目录与内部编号

工作台用 [科研目录](catalog.json) 的连续编号和中文名称显示正式科研实验。下表左侧为历史文档、归档目录、评测身份及 URL 参数 `id` 使用的编号。右侧为工作台显示编号。旧文档沿用其原编号。

| 内部编号 | 展示编号 | 实验 |
| --- | --- | --- |
| EXP-0001 | EXP-0001 | 车厢声学仿真与 RIR 验证 |
| EXP-0004 | EXP-0002 | 五种麦克风布局传统算法对比 |
| EXP-0008 | EXP-0003 | Pilot V2 数据集质量验证 |
| EXP-0009 | EXP-0004 | 车厢空间声学与镜像声源诊断 |
| EXP-0011 | EXP-0005 | Pilot V2 传统算法基线评测 |
| EXP-0012 | EXP-0006 | 双麦克风原生参考通道评测 |
| EXP-0014 | EXP-0007 | Small V2 数据集质量验证 |
| EXP-0016 | EXP-0008 | SpatialNet 区域拾音可行性验证 |
| EXP-0017 | EXP-0009 | SpatialNet 基线模型训练与收敛分析 |

开发验证见 [开发验证说明](../docs/DEVELOPMENT.md)。应用可用同一目录版本重复启动，编号映射只读。用户编辑和回收记录存于本地运行区。
