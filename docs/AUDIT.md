# ZonePick 项目审计与开发记录

## 当前项目状态

单区域 CLI 和 Web 保留。基准优先建设统一数据、四区空间合同与评测口径。B00/B01 已验收。B02–B05 跑通开发数据、RIR 和四区基线。B06 完成生成入口及容量预检，正式清单待冻结。B07 已实测单卡训练、恢复和 CPU 双进程 DDP。公开结果见 [实验索引](../experiments/INDEX.csv)。

## 技术问题追踪

| 问题 | 当前处理与验证 |
| --- | --- |
| 资源路径与 CAVEMOVE 大包 | 按实测根目录配置，Python ZIP64 全包校验与暂存解压通过。 |
| 跨集合说话人泄漏 | 语料命名空间、路径/文件名一致性、任意两集合身份与录音互斥。真实语料复核见本轮时间线。 |
| 噪声通道丢失及 SNR 偏离 | 按录音分组，保留同步采样与裁剪。总叠加噪声在配置参考通道标定。 |
| 旧实验目录被清理 | 默认保留，显式临时模式只持有本次创建的目录。 |
| 算法输入污染与 MVDR 数值崩溃 | 每算法独立观测副本，Oracle 拒绝进入普通排名。几何 MVDR 保留迹比例加载，零能量频点使用导向权重，病态矩阵额外加载。 |
| CAVEMOVE 几何、虚拟参考、少 MIC 可辨识性 | 有待后续场景适配与验证。B01 两麦中轴对称性纳入测试。 |
| 正式训练及评测 | Pilot 开发闭环已执行。正式数据、分组泛化和参考协议待确认。 |

## 重要技术决策

事件级混合先以 M0–M9 完成。同一事件再按物理通道 ID 选择布局，固定 FL/FR/RL/RR 顺序。实测阵列保留自身几何。第五人可标为未归属并保留在混合及所有区外干扰中。虚拟参考与统一对齐由后续 Pilot 和评测阶段验证。

## 历史开发时间线

### 2026-11-22｜旧项目代码审计（以首次提交日期定位）

#### 旧语音处理代码审计与复用计划

本次审计读取原 `audio-ml-learning` 工作树（旧本地路径已失效，仅作历史记录），以 ZonePick [产品需求文档](PRD.md)、[技术架构](ARCHITECTURE.md)和[开发环境](ENVIRONMENT.md)为依据。以下路径均相对旧仓库根目录。复用顺序为 v0.1-A 的候选计划，具体几何、参考语音和验收口径仍需评审。

##### 复用结论

优先复用经过验证的逐通道卷积、频域 DAS 权重与合成，以及可配置化的音频读取和 STFT/ISTFT。旧实验的 DAS 入口把已知目标 RIR 转成导向向量，属于 Oracle。ZonePick 的常规 DAS 应从用户选择的区域和阵列几何得到指向。测量场景可作为固定预设或独立回归样例。MVDR、空间特征与训练先保留为后续路线的参考。

##### 场景与 RIR

| 旧实现 | 已核实的接口与行为 | 复用判断 |
| --- | --- | --- |
| `learning/spatial_audio/scene.py` 的 `load_rir_pair`、`load_array_geometry` | 接收 SOFA 目录、阵列编号和通道数。RIR 读取绑定 dEchorate 指定房间、两处固定声源、六组阵列和特定文件名，检查原始 `Data.IR` 为 `[1,5,48000]`、48 kHz。保持 SOFA 通道顺序，取前 M 路，返回两份降采样至 16 kHz 的 `[M,L]` RIR，以及从原始前 960 点最大绝对值估计的 Mic 0 相对时延 `[M]`（秒）。几何函数另返回麦克风 `[M,3]` 和声源 `[2,3]` 米坐标。 | 仅作为测量数据适配器；早期峰是近似，不能保证为直达声。固定测点不可按用户任意坐标重新标注。 |
| `choose_different_speakers` | 接收路径列表和调用方 NumPy RNG，根据 `speaker/chapter/file` 层级返回两位不同说话人的文件路径。说话人排序，文件抽样受传入顺序影响。 | 只适用于对应语料布局。MVP 可直接在配置指定两段获准使用的音频。 |
| `load_speech_segment` | 输入路径、目标样本数和采样率（默认 16 kHz）。SoundFile 解码单声道，按有理比例重采样，从头截取或尾部补零，返回 float64 `[N]`。 | 可作为音频读取候选。明确校验请求采样率和长度，另行定义多通道读写。 |
| `convolve_rir` | 输入单声道 `[N]` 和 RIR `[M,L]`，逐路 FFT 线性卷积，取前 N 点得到 `[M,N]`，保持通道顺序。 | **直接复用候选**。现有测试确认截尾行为；如需要保留混响尾部，应在场景协议中确定。 |
| `build_speech_scene` | 默认种子 42、阵列 1、五路、16000 样本、0 dB 输入 SIR。默认读取 LibriSpeech `dev-clean` FLAC 和 dEchorate SOFA。先构造五路，通过 Mic 0 功率比缩放干扰，再截取前 1/2/3/5 路。返回 `mixture/target/interference [M,N]`、两份 RIR、目标 TDOA、真实坐标、路径、种子和缩放参数。 | 保留混合与参考生成思路。拆除固定目标身份、数据目录、阵列和参考通道假设，推理入口仅接受观测和可用空间条件。 |

`learning/common/paths.py` 默认相对旧仓库定位 `data/`，可由 `AUDIO_LEARNING_DATA` 覆盖。主要共享函数没有绑定个人绝对路径，实验入口仍依赖旧仓库结构、数据命名与 Python 导入路径。审计确认默认测量场景可读取。公开发布前仍需核实源码及每项语料、RIR 的使用和再分发权限，本次在旧仓库浅层未找到独立许可证文件。

##### 时频、阵列处理与评价

| 旧实现 | 已核实的接口与行为 | 复用判断 |
| --- | --- | --- |
| `learning/spatial_audio_nn/scene_utils.py` 的 `RIRPair`、`split_speakers`、`read_random_speech_segment` | `RIRPair` 保存两份 `[M,L]` 和参考通道相对时延 `[M]`（秒）。划分函数按 LibriSpeech 说话人 ID 返回两份排序路径列表，每侧至少两位说话人。随机裁剪接收已有 16 kHz 单声道、长度与 RNG，返回 float64 `[N]`，短片段补零。 | 后续训练可借鉴按说话人隔离和显式 RNG。MVP 用固定输入；时延及 RIR 留在仿真或 Oracle 路径。 |
| 同文件的 `stft_spectrum`、`istft_waveform` | 16 kHz、Hann 256 点、128 点帧移、零边界及末帧补齐，使用 SciPy 默认 spectrum 缩放。输入 `[N]` 或 `[M,N]`，输出 `[F,K]` 或 `[M,F,K]`，通常 `F=129`。逆变换接收单通道谱 `[F,K]`，末尾裁至请求长度。 | 可借鉴成对变换，显式传采样率、窗和长度；逆变换接口当前只承诺单通道。测试短于一窗、尾帧和同长度重建。 |
| `learning/speech_signal_processing/Frequency_Process/STFT.py`、`STFT_librosa.py` | 教学用分帧 FFT 和 librosa 绘图，读取示例文件、保留源采样率，运行流程与绘图相连。 | 保留作教学参考。首版使用已验证的 SciPy 变换路径。 |
| `learning/spatial_audio/spatial_utils.py` 的 `simulate_delay`、`build_spatial_source`、普通互相关与 GCC-PHAT 系列 | 延迟函数 `[N] -> [N]`，正值为延后，边界补零并支持分数采样；双麦构造堆叠原信号和延迟信号 `[2,N]`。估计器输入两条波形、最大采样延迟等参数，返回有符号采样延迟，`calc_estimate_tdoa` 可转换成秒或毫秒；`tdoa_to_doa` 按双麦几何输出角度。 | 可作为合成和符号检查参考。混合语音的主峰未必属于目标区域，定位不进入首版必需流程。 |
| 同文件的 `steering_vector`、`rir_steering_vectors` | 前者输入频率、以阵列法线为基准的角度、阵元索引和间距，返回 ULA 导向 `[M]`。后者用目标实测 RIR 的早期响应（默认 320 点）得到相对 Mic 0 的复数 `[F,M]`。 | ULA 实现仅用于满足其假设的线阵。首版可用各麦到区域代表点的几何延迟构造单位幅度导向；RIR 导向仅作 Oracle。 |
| 同文件的 `beamformer_weights`、`apply_beamformer` | 输入混合谱 `[M,F,K]` 与导向 `[F,M]`，返回 `[F,M]` 权重。DAS 取导向相位并除以导向幅值和，单位幅度时是等幅平均。应用时按通道共轭求和，输出 `[F,K]`。 | **直接复用候选**，沿用变换轴与共轭约定，限制常规入口可接受参数为观测和几何来源，验证参考通道、空维、有限值及分母。 |
| 同文件的 `estimate_spatial_covariance`、`mvdr_weights`、`masked_spatial_covariance` | 未中心化协方差 `[M,K] -> [M,M]`；MVDR 由协方差与 `[M]` 导向求 `[M]` 权重，加载由外层完成。掩码协方差输入 `[M,F,K]` 和非负功率权重 `[F,K]`，输出 `[F,M,M]`，低权重频点回退至混合协方差。 | 后续可复用。旧 `mvdr` 分支默认用纯干扰谱，`mvdr_mixture` 用混合谱；外部协方差及掩码是否属 Oracle 取决于来源。 |
| 同文件的 `evaluate_scene_beamformers`、`component_sir`，以及 `experiment.py` 与 `05_das.py` 至 `09_spatial_interference_mvdr.py` | 传统频域实验用 16 kHz、512 点窗及半窗重叠，得 `F=257`，参考为 Mic 0。导向来自目标 RIR。冻结权重应用于混合与独立分量，返回长度 N 波形及目标/干扰功率比。时域 MVDR 练习直接从目标和干扰的真实分量取协方差。 | 频域分量加性和固定权重评价思路可借鉴。旧入口均含 Oracle 条件，混合协方差分支也沿用真实 RIR 导向。时域单权重诊断不作为宽带基线。 |

`scene_utils.component_snr` 是带 EPS 的分量功率比，双静音会得到 0 dB。旧 `component_sir` 则拒绝零功率分量。`learning/speech_enhancement/audio_utils.py` 的 `calculate_snr` 基于参考与估计的误差，语义不同。首版应另行确认 SI-SDR 的对齐、参考和无效值策略。

##### 空间特征与学习实验

- `learning/spatial_audio_nn/13_spatial_feature_representation_exercise.py` 从混合谱计算相对 Mic 0 的 IPD 与 ILD，每个通道对输出 `[F,K]`，堆叠为 `[M-1,F,K]`。相位编码和 ILD 裁剪可作为后续特征设计参考，需固定通道对顺序、符号和静音规则。
- `15_target_condition_exercise.py` 至 `17_conditioned_mask_network_exercise.py` 中的条件沿用旧目标和干扰身份，监督掩码来自独立分量。`18_spatial_region_exercise.py` 读取真实声源与阵列位置，按到阵列中心的距离区分远近。几何坐标可供仿真标注和评价。目标身份、远近索引和真实声源位置均不得替代常规推理的区域条件。同一混合样本上拟合与再评估只能验证学习机制。
- `hybrid_nn_mvdr.py` 的实际路径用混合对数幅度 `[M,F,K]` 预测 Mic 0 的三类功率掩码 `[3,F,K]`，后续做目标掩码、WPE 和通道平均。它整批堆叠预生成数据，用 PyTorch MSE 训练。使用预测掩码与真实分量生成的理想掩码分别评价。训练和验证从 `dev-clean` 按说话人切分，测试用 `test-clean`，阵列按 1–4、5、6 分配。可参考其划分与冻结滤波器评价设计；首版无需训练或 WPE。
- `jointly_optimal_cbf.py` 直接把实测目标 TDOA 转成逐频导向用于处理，属于 Oracle 对照。`learning/speech_enhancement/dataset.py`、`train.py` 是单声道混合与干净标签的训练流程，可参考 DataLoader 和训练验证职责，输入缺少阵列与区域条件。

##### 推理边界与验收风险

- **区域指向**使用预先确定且可由用户配置的圆心与阵列坐标，候选方案按共同高度或明确投影约定求传播时延，以显式参考麦克风为零。记录指向来源、声速、单位和通道顺序。预设测试应至少包含目标偏离圆心的场景，确保推理未把真值位置自动替换为指向。
- **参考隔离**将场景配置中的逐源位置、RIR、独立语音和标签留在仿真、训练或评价路径。应用层独立传递混合波形、采样率、阵列和区域给 DAS。未增强输入使用同一参考通道。调整或移除参考时，保留同一观测和区域，验证推理波形不变。缺参考时报告指标不可用。
- **评价可比性**预先固定参考通道上的目标分量、对齐规则和裁剪长度。若计算分量 SIR，以同一组从允许输入得到的固定权重处理双方分量，避免分别估计权重或将重建残差混称干扰。输出 WAV 前统一检查增益、裁剪和量化，指标口径与试听产物应可追溯。
- **数据泄漏**后续训练记录语料、说话人、片段和 RIR/房间版本与划分，避免同一说话人或不同裁剪的同一录音跨集合。若主张泛化到未见房间，还需按房间隔离。测试集合不参与算法或区域参数选择。Oracle 与常规运行分别记录信息来源和结果。

##### 环境与验证证据

- 使用 WSL2 中已有的 Conda `pytorch`，实测 Python 3.9.25、PyTorch 2.0.1。NumPy 1.24.4、SciPy 1.13.1、SoundFile 0.13.1、h5py 3.14.0 和 tqdm 4.70.1 可导入，`nara_wpe.wpe` 亦可导入。NumPy/SciPy 首版路径不依赖 PyTorch GPU 或 Triton。
- 使用 `python -B` 在 CPU 运行旧仓库现有 10 项单元测试，全部通过。数值覆盖包括 RIR 截尾卷积、随机裁剪与 RNG 状态、STFT 往返、掩码协方差、固定波束权重及分量加性。
- 使用旧默认配置（阵列 1、种子 42、0 dB 输入 SIR）做一次只读 CPU 冒烟检查。混合与目标 RIR 均为 `[5,16000]`，研究 STFT 为 `[5,129,126]`，参考通道往返重建通过 `1e-12` 绝对容差检查（NumPy 默认相对容差）。旧 Oracle DAS 权重为 `[257,5]`，DAS、纯干扰协方差 MVDR 和混合协方差 MVDR 均返回长度 16000 的混合输出及有限 SIR。此检查只验证旧实验执行和形状。
- **待运行验证**包括区域几何 DAS 在合成延迟与偏心目标上的行为、参考通道变更、区域边界、无参考推理，以及写出 WAV 后的端到端重跑。未运行学习实验、GPU 路径或完整依赖矩阵，不能据此推断其性能。

##### v0.1-A 最小实现顺序

1. **固定候选输入契约**。两个静止说话人、五通道、16 kHz、二维区域。记录坐标单位、通道映射、参考麦克风和种子。固定测量预设只用对应测点，若首版需要移动声源则单独实现可配置的几何仿真路径。
2. **打通场景生成和区域标签**。读入两段获准发布或本地持有的语音，卷积并混合出 `[5,N]`。区域成员只用于仿真参考生成和场景校验，常规推理独立接收区域几何。确认空区域、多声源和边界行为。
3. **接入常规 DAS**。从圆心或评审选定的区域代表点求相对传播时延，构造逐频几何导向，使用成对 STFT/ISTFT 合成同长度波形。用已知延迟合成样例验证对齐方向、参考通道和单位响应。
4. **接入命令行与评价**。用同一混合信号保存未增强参考通道和增强 WAV、已解析场景、算法参数与指标。候选首项为 SI-SDR，待确认参考和有效性规则。日志保存运行标识、代码版本和指向来源。
5. **验收 CPU 闭环**。固定配置重跑，核对形状、长度、采样率、通道顺序和记录。独立测试无参考和偏心目标，记录耗时和内存。根据样例结果确认容差和后续性能目标。

### 2026-11-27｜服务器迁移与全面审计

#### ZonePick 项目审计 · 2026-11-27

##### 1. 项目基本信息

工作区为 `ZonePick 仓库根目录`，远程为 [zxw040906/ZonePick](https://github.com/zxw040906/ZonePick)，`pyproject.toml` 标记版本 0.1.0。当前实物是离线单区域拾音原型与小规模对比工作台。以下按证据使用“已实现且验证通过”“已实现但未验证”“仅有接口或文档规划”“尚未实现”。单元测试夹具通过与实测数据闭环通过分别注明。

##### 2. Git 状态及认证修复结果

| 项目 | 检查结果 |
|---|---|
| Git / 分支 | Git 2.25.1，`main` 跟踪 `origin/main`，HTTPS fetch/push URL 为 `https://github.com/zxw040906/ZonePick.git` |
| 提交与远端 | `git rev-parse HEAD origin/main` 两者均为 `abdbac36d78a9d8cf9c46691665937a259eb99f2`，`git ls-remote origin refs/heads/main` 独立返回相同 SHA，领先/落后均为 0 |
| 提交身份 | 初次 `git var GIT_AUTHOR_IDENT` 报 `fatal: unable to auto-detect email address`。核对最近六次历史提交后，通过 `git config --local` 设置历史作者 `zxw040906` 及同一历史邮箱，作者和提交者检查均通过。配置只写入 `.git/config` |
| 本地配置 | `git config --local --list` 检查到标准 `core` 设置、`remote.origin.url/fetch`、`branch.main.remote/merge/vscode-merge-base` 以及修复后的 `user.name/email`。邮箱可在本机用 `git var GIT_AUTHOR_IDENT` 核对 |
| GitHub HTTPS | GitHub 页面返回 HTTP 200，公开分支可读。`GIT_TERMINAL_PROMPT=0 git push --dry-run origin HEAD:refs/heads/main` 返回 `fatal: could not read Username for 'https://github.com': terminal prompts disabled`，本终端的 HTTPS 写认证未验证通过。未发现已配置的 Git credential helper，`gh` 不在 PATH |
| SSH | `ssh -T` 非交互探测 GitHub 22 及官方 SSH 443 入口，两者在外层 8 秒超时（退出码 124），未取得握手或认证结果。SSH 连通性和密钥有效性分别待核实 |
| VS Code | 该终端无法确认本地 VS Code Accounts 与远端扩展宿主的登录状态。已登录扩展与当前终端可用的 Git 凭据是两项独立检查 |

**需用户授权的步骤。** 继续使用 HTTPS 时，可在实际执行 Git 的环境使用支持浏览器登录的 Git Credential Manager。由用户在 GitHub 浏览器页面确认正确账号及仓库访问。若该环境后来已有 GitHub CLI，用户可在对应终端运行 `gh auth login --hostname github.com --git-protocol https --web` 并在浏览器完成设备授权，用 `gh auth status` 查看状态。在仓库内可用 `git -c 'credential.helper=!gh auth git-credential' push --dry-run origin HEAD:refs/heads/main` 验证该次命令的认证。写权限确认后再由用户决定实际操作。VS Code Remote-SSH 用户应在远程窗口终端复核这一过程。此轮未安装认证工具。 [GitHub HTTPS 和 SSH](https://docs.github.com/en/get-started/git-basics/about-remote-repositories) · [GitHub 凭据管理](https://docs.github.com/en/get-started/git-basics/caching-your-github-credentials-in-git) · [gh auth login](https://cli.github.com/manual/gh_auth_login) · [VS Code Git 认证](https://code.visualstudio.com/docs/sourcecontrol/faq#_authentication)

| 现有暂存修改 | 相对 GitHub main 的实际差异 |
|---|---|
| `README.md` | 更新就绪数据说明和样例路径 |
| `configs/datasets.example.yaml` | 改用项目内语音目录，新增 AISHELL-3、DNS noise 和 DNS RIR，禁用未落地的实测数据 |
| `docs/DATASETS.md` | 更新表格路径和本机可用性，仍保留历史环境的下载和校验叙述 |
| `docs/LEGACY_CODE_AUDIT.md` | 更新数据相关说明 |
| `src/zonepick/workbench/noise.py` | 只替换两个默认噪声路径和行尾注释，筛选和解码逻辑未变 |

五个文件共 16 行新增、13 行删除，`git diff --cached --check` 通过。以上是与 DeepSeek 迁移叙述吻合的可观测差异，暂存内容无法确定作者或工具。首次状态另见未跟踪 `test.py`（605 字节）。后续复查该路径已不存在，本轮命令没有操作该文件，原因及归属未验证。五项暂存修改均保留。

`git ls-files data .vscode` 无输出。`git check-ignore -v` 证实 `/data/`（含两个链接及下载日志）、`/runs/`、`/outputs/`、`/configs/local/`、`.vscode/`、`.env`、`*.key`、`*.pem`、常见模型权重、WAV/FLAC/SOFA/ZIP 已受规则覆盖。受控目录外的 `*.tgz`、`*.tar.gz`、`*.h5`、`*.hdf5`、`*.npy`、`*.npz`、`credentials.json`、`.netrc` 未被测试规则匹配，第三方凭据文件也不能仅凭扩展名保证覆盖。审计未修改忽略规则。

##### 3. 服务器与开发环境

| 检查项 | 实测 |
|---|---|
| Linux / CPU / 内存 | Ubuntu 20.04.6 LTS，AMD EPYC 7543，单路 32 物理核 / 64 逻辑 CPU，125 GiB RAM，测试时约 119 GiB available，8 GiB swap |
| 磁盘 | 项目位于 `/dev/sda1`，`df -h .` 见 7.3 TiB 总量、4.2 TiB 已用、2.8 TiB 可用 |
| GPU | 两张 RTX 3090，各 24,576 MiB。初检每卡 1 MiB、0% 利用率，`nvidia-smi` 未列运行进程 |
| NVIDIA / CUDA | 驱动 595.104.02，`nvidia-smi` 显示兼容 CUDA 13.2。PyTorch 编译 CUDA 11.8，运行可用。PATH 未找到 `nvcc` |
| Python / Conda | 当前 `base`，`Conda base 的 Python`，Python 3.11.7。`conda env list` 未列文档示例的 `pytorch` 环境 |
| 科研库 | NumPy 1.24.0、SciPy 1.11.4、SoundFile 0.12.1、h5py 3.9.0、PyTorch 2.4.0、torchaudio 2.4.0、pystoi 0.4.1、pesq 0.0.4、pytest 7.4.0。PyRoomAcoustics、TensorBoard 导入时报 `ModuleNotFoundError` |
| 声明冲突 | NumPy 满足声明。SciPy、SoundFile、h5py 低于 `pyproject.toml` 下限 1.13、0.13、3.14。源码经 `PYTHONPATH=src` 可运行，安装解析与新环境重建未验证 |
| CUDA / DDP | `torch.cuda.is_available()=True`，两张卡和 CPU 分别完成 4 元素求和，均得 4。Distributed 与 NCCL available 均 True，具备两卡 DDP 基础。未验证进程组、集合通信或真实训练 |

##### 4. 数据集完整清单

`du -hL data` 显示本地数据与两个链接目标合计约 60 GiB。项目中数据路径均以 `` 为绝对前缀。体积来自 `du -hL` 实际分配空间，语音目录体积含留存压缩包。音频时长按每个可读文件 `frames / samplerate` 累加，多通道每文件计一次。缺失数据的本地占用、文件数、时长、采样率、通道、作者所用划分均记为未验证，且本项目配置路径未发现目录、压缩包或链接。外部仅按项目链接或文档明确指向的依赖定位。

| 本机数据 / 版本 | 绝对路径、链接、占用与解压 | 实物统计 / 官方划分 | 空间及项目适配 |
|---|---|---|---|
| AISHELL-3 1.0，普通话 | `data/raw/AISHELL3`，非链接约 44 GiB。留存 `data_aishell3.tgz`（19,057,141,777 B），已展开 `train/wav` 约 19 GiB、`test/wav` 约 6.7 GiB | 本地 train 63,262 WAV / 174 人，test 24,773 WAV / 214 人，合计 88,035 WAV / 218 人。按 `SSBxxxx` 父目录提取说话人，170 人跨官方命名的 train/test，同一说话人目录与文件名组合的交集为 0。现有目录划分无法满足说话人互斥。全量文件头实测 train 227,420.55 秒（63.17 h）、test 80,803.62 秒（22.45 h），合计 85.62 h。全部 44.1 kHz 单声道，0 头读取失败。每部分抽查 64 个为 PCM 16-bit | RIR、噪声类别、空间坐标 N/A，安静室内单声道录音。两边各抽一个文件经 `read_audio/speech_segment` 可正常读取并重采样，场景和检查 CLI 均未适配 AISHELL-3 |
| LibriSpeech OpenSLR SLR12 英语 clean 子集 | `data/raw/LibriSpeech/LibriSpeech`，非链接。父目录含三个 `.tar.gz` 共约 6.6 GiB，解压约 7.0 GiB，合计约 14 GiB | 33,862 FLAC，111.38 h，全部 16 kHz 单声道，0 头读取失败。官方 `train-clean-100` 28,539 / 100.59 h / 251 人。`dev-clean` 2,703 / 5.39 h / 40 人。`test-clean` 2,620 / 5.40 h / 40 人。文件名前缀与说话人目录为 ID，三个官方子集共 331 人、两两无交集。其他官方子集未发现 | 类别、RIR、坐标 N/A。已适配，CLI 抽查和真实自由场闭环通过。[OpenSLR SLR12](https://www.openslr.org/12) |
| 标记为 DNS noise 的本地 17 类子集，正式来源及版本未验证 | 项目链接 `data/raw/DNS_noise/noise_17class` → `外部 DNS-Challenge-master/noise`，约 2.5 GiB。在审计范围内未见对应压缩包，已存在实物 | 272 WAV / 22.67 h，均 16 kHz 单声道，0 头读取失败，17 类各 16 文件。说话人及 ID N/A，官方训练划分未验证 | RIR N/A，本地文件未附可用坐标。普通读音频通过，现有噪声入口适配失败，272 个文件均不匹配 UrbanSound8K 正则。同类 `ch01.wav` 到 `ch16.wav` 均为 300.004 s。如按每组同一录音计，仅约 85 分钟。目录名和分通道结构与官方 DEMAND 1.0 发布高度吻合，包含疑似真实私家车 `TCAR` 样例，实际文件来源、阵列配准与速度未通过校验确认。仓库命名不能证明其 DNS 版本。[DEMAND 官方发布](https://zenodo.org/records/1227121) · [Microsoft DNS 官方仓库](https://github.com/microsoft/DNS-Challenge) |
| 标记为 DNS RIR 2021 的本地八通道子集，正式来源及版本未验证 | 项目链接 `data/raw/DNS_RIRS/rirs_8ch` → `外部 DNS_noise_2021/RIRS`，约 8.9 MiB。在审计范围内未见压缩包，已存在实物 | 36 WAV、累计 36.00 秒，每文件 1 秒，均 16 kHz 八通道，0 头读取失败。RT60 文件名范围 0.26–1.23 s。说话人、噪声分类 N/A，官方划分未验证 | 含 RIR，本目录只见 WAV，麦克风/声源对应坐标与车内来源未验证。通用 WAV 读取通过，场景无 DNS RIR 适配器 |

DNS 噪声目录类别（均带 `_16k` 后缀）为 `DKITCHEN`、`DLIVING`、`DWASHING`、`NFIELD`、`NPARK`、`NRIVER`、`OHALLWAY`、`OMEETING`、`OOFFICE`、`PCAFETER`、`PRESTO`、`SPSQUARE`、`PSTATION`、`STRAFFIC`、`TBUS`、`TCAR`、`TMETRO`。未见专用空调或风噪类别。

| 项目未落地的数据 | 项目路径和官方属性 | ZonePick 状态 |
|---|---|---|
| In-Car McVAMPIRE V1.0 | `data/raw/McVAMPIRE/V1.0`，文档所指 `旧共享数据目录/McVAMPIRE` 也不存在。官方为真实八座三排车内数据，14 麦、口部及扬声器 RIR、行驶噪声。代码期望 24 kHz 14 通道，`geometry.mat` 有麦克风和口部坐标。说话人 N/A（口部模拟器），官方训练划分未验证 | 固定测点 RIR 适配器夹具通过，实物读取未验证。车载场景和噪声样例无法运行。[Zenodo V1.0](https://zenodo.org/records/12806684) |
| CAVEMOVE（文档标 v4） | `data/raw/CAVEMOVE`，文档所指 `旧共享数据目录/CAVEMOVE` 不存在。官方含四车型、两种录制布置、车内静态 RIR、静止与行驶噪声、通风/空调条件。代码检查预期 16 kHz 八通道。可用精确三维坐标、说话人标签和官方训练划分未验证 | `inspect_datasets` 仅能抽查 WAV，无仿真适配器。历史文档的 1,430 WAV、MD5 及库存不可用作本机证据。[官方数据](https://zenodo.org/records/17404917) · [官方合成 API](https://github.com/SPL-FORTH-ICS/CAVEMOVE) |
| dEchorate | `data/raw/dEchorate/rir`，示例固定 SOFA 测点。官方为室内实测 RIR，含源和麦克风三维坐标、早期反射标注。代码期望 48 kHz 五通道。本机 SOFA 版本未验证，官方训练划分未验证，说话人 N/A。非车内 | 固定房间两测点 SOFA 适配器夹具通过，实物无从验证。[作者仓库](https://github.com/Chutlhu/dEchorate) · [SOFA 发布目录](https://www.sofaconventions.org/data/database/dechorate/) |
| UrbanSound8K | 项目内未发现目录或链接，旧代码指向另一机器的路径。官方 8,732 个短片、10 类、10 folds，含空调、喇叭、怠速发动机等环境声。说话人、RIR、坐标 N/A。非专用真实车内阵列 | 仍实现按 UrbanSound8K 文件名提取类 ID 的枚举，当前默认根指向 DNS，实测失败。[数据主页](https://urbansounddataset.weebly.com/urbansound8k.html) |
| 独立驾驶噪声 | `data/raw/driving_noise` 未见。代码期望文件名以速度数字和 `kph` 开头 | `list_noise_files(NoiseConfig(kinds=["driving"]))` 实测 `ValueError: 未找到行驶噪声` |

`data/cache`、`data/rir`、`data/split` 及 `data/scenes/{train,val,test}` 未见实际样本或 manifest。其余识别到的 `data/raw/dl_logs` 约 628 KiB，为下载和解压相关记录。未扫描其他项目目录。正式数据版本、原始来源与下载完整性须以校验清单为准，本轮未重读整包做哈希。

##### 5. 当前代码架构

| 模块 | 已实现和验证边界 | 复用判断 |
|---|---|---|
| `main.py`、`src/zonepick/__main__.py` | 一键对比与 HTTP 服务闭环通过，CLI 提供 datasets/run/serve/compare/split。两种比较入口默认算法和噪声行为不同 | 保留编排思路，清理范围和默认值需收敛 |
| `application/datasets.py` | JSON 语法配置，本地优先，目录抽查。实际只检查 LibriSpeech、dEchorate、McVAMPIRE、CAVEMOVE | 可复用路径解析及抽查框架 |
| `application/__init__.py` | 双源仿真配置、录音模式、几何、直接 DAS 和原子写出。自由场实物及录音夹具验证 | 可复用通道顺序管理和结果写出 |
| `audio/__init__.py`、`simulation/`、`regions/` | SoundFile 音频 I/O、重采样、STFT、RIR、混音、二维圆成员判断。测试边界和阵列声道顺序 | 基础工具可复用，样本、参考和标签合同需扩展 |
| `algorithms/` | 注册表、`load()/enhance()` 和单区域输入接口。identity、DAS、MVDR 已运行。Oracle 有诊断类 | 传统基线和接口可复用，公平隔离需强化 |
| `workbench/` 与 `evaluation/` | 同输入比较、评分、汇总、分组划分通过样例或单测。噪声真实数据映射失败 | 评分基础和划分逻辑可复用，协议需完整化 |
| `web/server.py` / `static/index.html` | 标准库 HTTP 后端、单 HTML 页面、场景预览和音频/对比 API | 适合作为本机调试工具 |
| `tests/`、`configs/`、`docs/` | 40 项测试。四个预设。README 和 ARCHITECTURE/PRD/CHARTER 描述路线，DATASETS/ENVIRONMENT/LEGACY 含前环境信息 | 测试夹具和预设可复用。文档架构和数据状态以现有源码/文件为准 |

`training/`、混合模型、纯神经网络模型、数据加载训练循环、检查点读写和多卡训练代码均尚未实现。插件 `kind="hybrid"/"neural"` 和 `load()` 为扩展接口。旧项目审计里的 GCC-PHAT/TDOA→DOA 仅有文档引用，当前树无 DOA、GCC-PHAT、MUSIC、SRP-PHAT 实现和注册。几何预测到达时差已实现。

##### 6. 已实现算法及验证结果

通过 `PYTHONPATH=src python -m zonepick compare --config configs/scenarios/free_field.json --algorithms das mvdr --output-root <临时目录>` 和基础应用入口，在现有 `free_field.json`、16 kHz、32,000 样本、5 通道、两条真实 LibriSpeech `dev-clean` 语音、关闭环境噪声的同一试验中，落盘混合为 `(32000,5)`，各算法、参考、独立目标/干扰为 `(32000,1)`，重新读取后全为 16 kHz 且有限。内存算法约定为 `[M,N] → [N]`。

| 算法 | 实现及状态 | SI-SDR / 提升 dB | SDR / SIR / SAR dB |
|---|---|---:|---:|
| identity | 参考通道透传，已验证 | −0.379 / 0.000 | −0.379 / −0.379 / 321.023 |
| DAS | `classical.enhance` 对区域中心与指向高度做几何相位对齐后等权平均，已验证，含多通道数和相位符号夹具 | 0.299 / +0.678 | 0.299 / 6.322 / 2.457 |
| MVDR (sample) | `MvdrAlgorithm.enhance` 默认全帧样本协方差，已验证 | 6.317 / +6.696 | 6.312 / 29.800 / 6.336 |
| MVDR (speech_absence) | 同场景启用默认 0.3 能量分位，已验证 | 6.388 / +6.767 | 本轮未记录 |
| Oracle | `oracle.py::OracleTarget` 可返回外部注入的 `_target`。默认未导入，完整受控注入及排名剔除尚未实现 | N/A | N/A |

CLI 单次 RTF 约为 identity 0.000005、DAS 0.0027、MVDR 0.0062，计时区间仅包含插件 `enhance`，数据读取、仿真、初始化和保存另计。

MVDR 的数学与实际命名如下。

- 令 `τ_m=(||p-r_m||−||p-r_ref||)/c`，几何导向 `d_m(f)=exp(−j2πfτ_m)`，在参考通道归一为 1。代码按频点求 `z=solve(R,d)`，`w=z/(dᴴz)`，输出 `wᴴX`，iSTFT 至原长。Nyquist 权重取实部会改变该频点的理论约束。
- `_noise_covariance` 估计 `R=Σ_t x_t x_tᴴ/T + α·tr(R_sample)/M·I`，默认 `α=0.01`。默认估计是含目标和所有干扰的混合协方差，低能量模式依据跨频和麦的总能量筛帧，少于两帧回退全帧。低能量与目标缺席的等价关系未经验证。导向只用区域几何、自由场时延和单位幅值。失配时协方差可能压制区内目标。
- 实现是几何 steering-vector 形式的 MVDR。README、`main.py`、`algorithms/mvdr.py` 称 Souden 2010。Souden PSD 形式是 `R_n⁻¹ R_s u / tr(R_n⁻¹ R_s)`。当前无目标 PSD `R_s`，无迹归一计算。在匹配的秩一目标 PSD 及参考归一约定下形式可以等价。静音输入实测 `numpy.linalg.LinAlgError: Singular matrix`，因为相对迹加载仍为零。 [TorchAudio SoudenMVDR 公式](https://docs.pytorch.org/audio/stable/generated/torchaudio.transforms.SoudenMVDR.html)
- 分数是单个演示片段结果。两输入源、无车内 RIR 与环境噪声的成绩无法代表四区多人与低麦数性能。

##### 7. 仿真和数据生成能力

`simulation/__init__.py::free_field_rir` 用欧氏距离、线性两抽头分数延迟和 `1/r` 衰减建直达路径。`convolve` 通过 FFT 逐通道卷积并截为输入长度，尾响被截，缺少反射、散射、头部遮挡、车厢混响、设备响应和采样不同步。底层 `mix_sources` 能累加任意同维数源并保留 `[S,M,N]`，上层 `prepare_simulation` 限死恰好两个源，只读 LibriSpeech，场景固定 16 kHz。实测适配目前为 dEchorate 固定房型、两声源、五通道阵列，以及 McVAMPIRE 座位/方位选择和 `geometry.mat`，并将 RIR 重采样到 16 kHz。两适配器单测使用造出的格式夹具。

`regions.circle_members` 以二维欧氏距离含边界决定成员，不处理座椅语义、区域重叠、区域空占位或移动。`application.run` 和 `workbench.compare.prepare_scenario` 均要求区内恰好一人，并以 `components[~members, reference][0]` 只拿第一路区外干扰。仅取消双源入口检查会让多区外源丢失于参考、SIR 和导出。四区域同时输出、区域内多源求和、全量区外语音及噪声真值、批量生成/分片/缓存重用尚未实现。

`noise.py::inject_noise` 支持基于种子抽样、自由场随机方向卷积、相对目标标定与独立噪声分量。测试仅覆盖禁用及相关配置。DNS 迁移只改了路径，`list_noise_files` 仍使用旧 UrbanSound8K 文件名 `\d+-(\d+)-` 及 10 类编号，`dns_noise` 数据配置没有接入该函数。真实测试 `free_field` 开噪声触发 `ValueError: 未找到 UrbanSound8K 噪声`。驾驶噪声目录独立测试也触发 `ValueError`。`_noise_at_mics` 在 captured 分支前裁成首路，阵列多通道情况下会退回随机方向渲染，并且缺少实测通道映射。两通道夹具的第二路原为零，实测输出第二路有 795 个非零样本。SNR 对每份噪声按第 0 通道标定，目标用配置参考通道，叠加后无总 SNR 校正。场景的 seed 与噪声随机种子未统一。

##### 8. 数据划分与公平评价机制

- `workbench/splits.py` 支持固定随机种子、按路径或组分配以及 JSON manifest 读写。默认组提取为相对路径第一串数字。以真实 LibriSpeech 根目录运行时，`train-clean-100/...` 的 251 人全部被合为键 `100`，实测只得 81 组，生成 train 57 组/32,251 条、val 12 组/792 条、test 12 组/819 条。通过 `python -m zonepick split --root data/raw/LibriSpeech/LibriSpeech --output <临时 manifest>` 复现相同条数。它还会重新分配官方 dev/test 的说话人。局部含数字的目录可能掩盖真实说话人 ID，按文件分配也可能造成跨集。AISHELL-3 官方命名的 train/test 实测已有 170 个共同说话人。相同路径的 manifest 可以覆盖，时间戳每次变化。零比例还可能被强制至少保留一组的逻辑覆盖。
- `assert_no_test_leak` 只比对给定字符串与 test 清单，已有单元测试。没有训练入口校验，也没有执行时绑定。无跨语言、噪声原始录音、车辆/路况、RIR 测量会话隔离实现。README 的“冻结”需要额外流程约束。演示引用官方 dev-clean，两条样例可用于功能验证。
- `compare` 只准备一次输入，`AlgorithmInput` 白名单含混合、采样率、阵列、参考索引和用户区域。正常插件的导向未用真值。冻结 dataclass 中的 NumPy 数组仍可原地修改，同进程插件共享它们，因此后续插件可受前一算法意外修改影响。Oracle 默认未注册，`compare` 并无按 `kind` 剔除逻辑。显式导入后调用当前普通入口会因无注入而失败。清单和导出的参考包含真值，供独立评测使用。
- `metrics.py` 的 SI-SDR、相对 identity 的 ΔSI-SDR、BSS-Eval 风格单干扰投影 SDR/SIR/SAR、RTF 和均值/总体标准差汇总已实现。其 SIR/SAR 中干扰参考只是一条区外语音，额外噪声进入残差。公式也存在近零残差给出极大 SAR 的现象，本轮 identity 约 321 dB。区域选择性仅为响应增益差函数，未建立工作台测量。STOI/PESQ 仅列可选指标，项目未调用。对空区域、同时多目标和全阵列统一参考的协议待定。
- `compare` manifest 记录场景、运行版本、部分噪声字段和指标，遗漏实际每算法参数、各输入内容校验、被抽取噪声片段与完整噪声配置。CLI `compare` 和 `main.py` 各自解析噪声开关。比较入口给插件空参数时不继承场景 `das` 的 FFT 或声速设定，传统 `run` 则会读取它们。比较实验需要明确记录这些差异。

##### 9. 可视化功能

`web/server.py` 和 `web/static/index.html` 含预设选择、二维和三维几何、拖动圆形区域、波形/频谱、试听、指标与对比页面。自定义场景 JSON 可写回配置目录。网页常规运行 POST 调用单区域 DAS，比较页读取已有多算法产物。一键入口退出后自动清理。

`python main.py` 在 `127.0.0.1` 临时端口启动，GET `/`、`/api/scenarios`、`/api/preview/free_field`、`/api/compare` 均为 200。独立 handler 实测对比详情和 `mvdr.wav` 均 200，POST `/api/runs` 返回 201 并输出真实 DAS 指标。实际浏览器绘制、旋转、拖动和播放器交互未验收。

##### 10. 与导师新要求之间的差距

| 目标 | 当前适配度 |
|---|---|
| 四区 FL/FR/RL/RR，对应区域保留幅度、抑制其余区域和噪声 | 当前每次只有一个几何圆和单路增强。区域标签、输出 `[4,N]`、四个目标构建、跨区串扰评价均待设计 |
| 四至五人同讲 | 本地中英两种独立语料均可选取多于五名说话人，底层卷积累加可复用。项目场景/API 限两人且一区一人，尚不可生成目标场景 |
| 8/6/4/3/2 MIC | `select_channels` 可按已有阵列选通道，不能替代物理位置相符的测量。8 麦为前后左右各 2。6 麦前排左右各 2、后排左右各 1。4 麦前后左右各 1。3 麦前排左右加后中。2 麦前后中轴。现有自由场为 5 麦直线，车内预设为另一种 14 麦测量阵列。尚无五套对应几何与同场可复核的 RIR |
| 真实混响与行驶、空调、风噪 | 本地未证实任何车内配准 RIR 或驾驶录音可用。本地疑似 DEMAND 的 TCAR 可作为候选车内噪声，分通道录音的同步、布置和工况仍需核实，现有工程未提供与目标布置的映射。通风、风噪专用样本及真实车内配置待核验 |
| 路线 A | identity、DAS、几何 MVDR 可做起点，尚无四区、多人、跨麦数真实基线 |
| 路线 B / C | 只有注册与推理接口，尚无掩码网络、纯 NN、训练、推理权重、数据集类或公平训练评估协议 |
| 规模化训练与复现 | 有语料、底层声学和基础划分工具，缺场景采样、批量生成、实测 RIR/噪声映射、版本化批次和自动泄漏检查 |

精确麦克风坐标、车厢几何、第五人标签、区域边界、多区域冲突策略、训练规模、交叉验证和模型架构均为待研究事项，本轮未定稿。

##### 11. 已发现的 Bug 与科研风险

1. **高优先级 · 双源及真值语义。** `prepare_simulation`、`application.run`、`prepare_scenario` 的双源、区内一人、取第一路区外干扰限制阻塞主要科研任务。工作台还在校验 reference 索引前访问 components，坏索引可能先抛 `IndexError`。
2. **高优先级 · 噪声。** DNS 路径与旧 UrbanSound8K 分类规则不匹配。captured 提前降成单通道。参考通道与 SNR 标定不一致。详见第 7 节。
3. **高优先级 · MVDR 复现与稳定性。** 算法别名与 PSD 形式不匹配。静音实测奇异，贴近零功率、低秩矩阵、几何失配和混响有待覆盖。参数记录不足会影响复现。
4. **高优先级 · 退出清理。** `main.py` 向 `cleanup_generated` 同时传入当前运行目录和整个 `runs/compare`。若已有历史结果，默认退出会递归移除。函数也遍历项目的 `__pycache__` 和 `*.pyc`。本轮执行前确认 `runs/` 不存在。默认退出清理了本轮产物，并清除了项目预先存在的可重建字节码缓存。
5. **中优先级 · 网页测试与代理。** 原环境结果 36 passed / 4 failed。失败用例为 `test_compare_routes_list_detail_and_audio`、`test_post_runs_application_config_and_links_result`、`test_scenarios_and_preview_expose_geometry_and_region`、`test_unknown_scenario_and_bad_region_return_readable_error`。定位 `tests/test_zonepick.py::WebTests.request` 224/231 行，`urllib` 回环请求被代理处理，HTTP 错误体为空，`json.loads` 抛 `JSONDecodeError: Expecting value: line 1 column 1 (char 0)`。独立探测直接看到 HTTP 502。仅凭进程参数 `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost` 复测为 **40 passed in 19.12s**。
6. **中优先级 · 环境与 Git 规则。** 实际版本低于声明，历史环境和数据描述混在当前部署文档。通用大文件和凭据文件的忽略覆盖存在空档。现有 CLI 的正确检查命令为 `python -m zonepick datasets`。`datasets-check` 会被 argparse 以 invalid choice 拒绝。

##### 12. 可以直接复用的代码

- `audio` 的解码、重采样、STFT/iSTFT 与 FLOAT WAV 写出，`simulation` 的逐源逐麦卷积与分量累加，`application.select_channels` 的通道映射。
- `regions.circle_members` 可继续用于诊断区域。`AlgorithmInput` 可作为显式推理边界。identity、DAS、几何 MVDR 可用作小场景传统对照。
- `runtime_metadata`、`workbench.splits` 的种子/组分配基本逻辑、`evaluation` 的信号投影评分和 Web 产物检查入口。使用现有测试夹具继续验证通道顺序、几何和参考口径。

##### 13. 后续建议检查和开发的事项

1. 先冻结数据来源、车内布置与通道映射证据，核对真实车辆 RIR、行驶/通风/风噪及许可证，并验证训练、验证和测试中的说话人、车型、会话及原始音轨分组。
2. 定义多人四区场景与标签合同、空区/多人同区处理、干声或参考麦声像的公平参考、五种配置配对比较条件。保持第五人归属、训练规模和验证方案开放。
3. 修通真实数据入口后建立数值基线，覆盖静音、零能量频点、强混响、阵列失配及多干扰。明确命名现有 MVDR，若比较 Souden 形式则记录目标和噪声 PSD 的估计方法与信息来源。将修正后的说话人分组在真实语料根目录上验证，避免使用演示 `dev-clean` 场景作为正式测试集。
4. 先统一产物清理范围、比较参数与数据哈希，再考虑批量生成和路线 B/C 训练接入，记录配置、提交、依赖、划分、权重、参考条件和聚合口径。

##### 14. 本轮实际修改的文件

- `.git/config` 写入本仓库级别提交者姓名和邮箱。
- `docs/PROJECT_AUDIT_2026-11-27.md` 新增，未暂存。
- 轻量运行的临时产物已清理。首次 pytest 使用了系统默认临时目录，复测显式将 TMPDIR 指到仓库内。一键入口也移除了项目已有的可重建 Python 字节码缓存，详见第 11 节。科研源码、现有暂存内容、数据、依赖及远端分支保持原状态。本轮没有提交或推送。

##### 15. 未完成或无法验证的事项

- GitHub HTTPS 写入需用户授权。SSH 探测超时。VS Code 本地与远程登录不能从当前终端判定。远端可读和提交身份均已验证。
- 当前没有真实车内场景、双语多人四区、五档实测阵列、混合/纯神经网络、训练及 DDP 集合通信闭环证据。实测 RIR 适配器只通过合成格式夹具。前端浏览器交互尚未实测。
- 原始数据归档完整性校验、DNS 子集的精确来源与版本、RIR 坐标配套及与车内条件的对应关系未验证。历史文档中的其他工作机数据可用性未归为当前机器事实。

### 2026-11-28｜数据资源整理与完整性验证

- 开始时工作区干净，本地与远端 `main` 同为 `9d7cd464e9484b95cfbbd9540c389bae9af71912`。复用现有数据和两个公共 DNS 软链接。环境见 [ENVIRONMENT.md](ENVIRONMENT.md)。
- CAVEMOVE 归档及说明与公布的 MD5 一致。Info-ZIP 6.00 报 3,318,804,110 extra bytes 和找不到中央目录，虽声明支持大文件与 ZIP64，仍未正确处理本包的 ZIP64 末尾偏移。现有 bsdtar 报 `Damaged Zip archive`。Python 3.10 `zipfile` 读出中央目录实际偏移 7,613,771,329、1483 成员及 8,695,241,895 展开字节。定位到 ZIP64 EOCD 与 locator 后通过全包 CRC，暂存解压并逐文件比较后发布。1438 个文件，1430 个 WAV 均可抽读，格式及分类见 [DATASETS.md](DATASETS.md)。
- McVAMPIRE 归档 111 个文件与解压实物逐字节一致。SoundFile 抽读 94 个 RIR 和 14 个噪声 WAV。SciPy 核对 MAT 结构，使用 LibriSpeech 短片段验证实测 RIR 卷积与同步多通道噪声。真实车厢预设完成 identity/DAS/MVDR 端到端对比。这一条短样例仅用于回归，旧两源指标不用于四区科研结论。
- LibriSpeech 实际 331 名说话人，官方 251/40/40，无共同身份。默认自定义划分 232/50/49 人，对应 23,613/5,251/4,998 条。AISHELL-3 实际 218 名，原始 train/test 共有 170 名。默认自定义划分 152/33/33 人，对应 61,771/13,369/12,895 条。内存划分与临时 CLI manifest 的统计一致，CLI 复写请求被拒绝。正式测试集尚未冻结。
- 本地噪声 17 组 272 路，RIR 36 个 WAV。两项公共数据的名称沿用本地标记，原始来源和登记版本继续待核实。
- 下载校验值、文件数量、有效根目录及各压缩包处置见 [DATASETS.md](DATASETS.md)。原始下载日志、PDF、说明和元数据保留。

- 逐个删除六份已验证的项目归档 `dev-clean.tar.gz`、`test-clean.tar.gz`、`In-Car_McVAMPIRE_V1.0.zip`、`cavemove_dataset.zip`、`train-clean-100.tar.gz`、`data_aishell3.tgz`。归档逻辑大小合计 33,999,159,516 B，释放已分配磁盘块 33,999,249,408 B（31.66 GiB，按删除前 `st_blocks × 512` 计算）。

### 2026-11-28｜B00 基础设施

对比工作台隔离每个算法的输入和监督真值。Oracle 由常规工作台拒绝运行。运行清单记录实际参数和噪声裁剪、通道、增益、种子与 SNR。几何导向矢量 MVDR 保留观测协方差和迹比例加载，零协方差频点用等权导向向量，病态矩阵用尺度归一后的有限额外加载。噪声归并到录音级并按参考通道标定总 SNR。常规运行使用唯一 ID 并保留，只有显式临时模式持有可清理目录。旧两源打分作为回归功能继续运行，统一四区评分遵循 [EVALUATION.md](EVALUATION.md)。

指定的 Planning with Files、Hindsight Coding Agent、Anti Defensive Writing 与 Shuorenhua 未在已安装 Skill 和仓库找到。复用本文件追踪状态与可重复步骤。Context7 核对了 SciPy `loadmat(simplify_cells=True)` 和 `resample_poly(axis=-1)`，实际执行版本为 1.15.3。

### 2026-11-28｜B01 四区空间建模

暂定车厢 1.6 × 2.8 × 1.4 m，x 左至右、y 前至后、z 底至顶。四区中线 x=0.8、y=1.4，线上点归右侧/后排。所有声源和麦克风在内域。统一配置供构建器、CLI 和 Web 数据接口使用。

| MIC 数 | 物理通道顺序 | 主观测 |
| ---: | --- | --- |
| 8 | M0 M1 M2 M3 M4 M5 M6 M7 | M0 |
| 6 | M0 M1 M2 M3 M4 M7 | M0 |
| 4 | M0 M3 M4 M7 | M0 |
| 3 | M0 M3 M8 | M0 |
| 2 | M9 M8 | M9 |

M9 与 M8 位于中轴，可观测到同一排左右镜像点的距离和传播时延相同。场景合同按固定区域求和，保留空区、同区多人、占用与语音活动及未归属声源。五布局共用主事件和场景 ID。公开推理对象只有观测与公开几何。跨 MIC 参考保留干净源、物理 MIC 参考和可选虚拟参考定义，虚拟点、延迟与主监督目标待验证。接口详见 [ARCHITECTURE.md](ARCHITECTURE.md)。

#### 验证结果

- 原始提交在 `zxw` 的 unittest 及隔离 pytest 中各通过 40 项。B00/B01 更新后，pytest 通过 59/59 项，包含真实 McVAMPIRE 短语音卷积、驾驶噪声及 CAVEMOVE 格式探测。最终一轮使用项目目录中的 pytest 与内存临时目录，11.57 s。
- 现有真实车厢预设 CLI 完成三种算法对比，配置与噪声信息保存于本地运行清单。正常五路输入的 MVDR 与历史实现最大绝对差为 `6.66e-16`，同时通过静音和无默认加载的秩亏 float32 用例。
- `main.py --temporary` 的本地 HTTP 冒烟测试覆盖几何和对比接口。停止后本次临时产物移除，运行前目录保持原状。测试另覆盖越界软链接及历史实验保护。
- 两份历史审计全文迁入此文件并按时间分段，移除不必要的服务器绝对路径。逐行核对 63 行与 173 行历史正文，下线原文件并检查全部项目文档的相对链接。

下一阶段 B02 实现车内声学仿真、RIR 生成和缓存，验证边界、传播时延、测量几何配准和虚拟参考的可行性。B05 的批量评测验收先于 B06。此轮保持小规模回归。

### 2026-11-29｜B02–B07 开发闭环与正式实验档案

- 起点为干净的 `a61979b`，远程 main 当时同 SHA。前轮指定的 Planning with Files、Hindsight Coding Agent、Anti Defensive Writing 与 Shuorenhua 未在当前已提供 Skill 中找到。Context7 核对了 [PyRoomAcoustics 公共分数延时的文档](https://github.com/lcav/pyroomacoustics/blob/master/docs/pyroomacoustics.room.rst)。NVIDIA Skill Finder 列出实时目录，未安装额外 Skill。沿用 zxw 环境、GPU 驱动和原始下载。
- B02 实例 `EXP-0001` 实测 40 条直达路径，两个后端最大峰值误差均 0.49555 样本。反射 RIR 形状 [4, 10, 641]。缓存首次写入 133.60 ms，热读取 1.61 ms。损坏恢复逐值一致，随机信号卷积加性误差 0。冷计时包含首次导入。当前鞋盒采用统一吸声系数，未估计 RT60。CAVEMOVE 逐头索引 1430 文件，Volkswagen Golf 原生分布式阵列的 d50_w0 RIR 与同条件 s60_w0 测量噪声完成 1 秒卷积混音，8 路、16 kHz、首通道实际 10.00000006 dB。McVAMPIRE 原阵列回归在本轮测试通过，实测阵列没有自定义几何配准。
- B03 本地资源索引包含 121,897 语音、328 RIR、1,518 噪声条目。后者包括 DNS 的 17 个真实录音组各 16 通道。开发语音和噪声按说话人及录音隔离，保留 LibriSpeech 官方 dev/test 和独立的 AISHELL 说话人。开发清单 SHA-256 为 `8be803abc7ee6c69913ae9251cae829f43a7c2aa74785065eca2d5b04e08b825`。语音说话人、录音路径及噪声录音跨集合交集均为 0。车厢开发仿真沿用相同基本尺寸，三个集合使用独立位置及 RIR。
- B04 `EXP-0002` 的 Smoke 实际生成 100 场景，537,781,968 字节，17.80 秒；复跑检查复用全部原分片，新写 0 场景。`EXP-0003` 的 Pilot 实际生成 1000 场景，800/100/100，中文/英文/混合为 387/413/200。实测 5,377,706,046 字节，113.05 秒，8.85 场景/秒。保留物理 M0 四区混响参考，当前每集合固定空间位置。两版共用开发资源和随机序列，Smoke 嵌套于 Pilot。
- B05 `EXP-0004` 对 100 个 Pilot 测试场景跑完三种算法及 8/6/4/3/2 MIC 的 6000 个区域评分行，失败 0。2 MIC 用公开代表点补偿到 M0 时间基准。逐场景、逐区域、串扰和配对统计均归档，DAS 与 MVDR 的十个平均 SI-SDRi 均为负。两个 8 MIC 场景另验证 STOI/PESQ。未比较干声、共享 M0 和各阵列域三个完整候选参考协议，也未进行独立 Oracle 实验。
- B06 正式配置 50,000/5,000/5,000 已做 dry-run，60,000 个事件的未压缩波形安装量估计 322.56 GB。按同机 Pilot 线性外推，10,000/60,000 个场景约 18.8 分钟/1.88 小时，HDF5 分片分别约 53.78/322.66 GB。实际资源 IO、生成配置及压缩可能改变该估计。正式冻结清单仍需确认，正式数据未生成。
- B07 `EXP-0005` 保留两次 CUDA 峰值统计初始化失败和修复后的真实运行。RTX 3090 AMP 完成 12 步，再续到 16；训练 L1 第 1 到第 16 步为 0.16039 和 0.10544，验证 L1 为 0.12569 和 0.10781。5,860 参数，检查点重载输出逐值一致。CPU/Gloo 两进程实际完成 2 步，聚合验证 L1 0.16483，两进程最终参数逐值一致。双卡仍有其他负载，NCCL 未实际执行。DDP 检查点支持推理，断点续训限单进程。`EXP-0006` 对加载第 16 步检查点测试了 8 个 Pilot 验证场景，CNN SI-SDR/SI-SDRi 为 −25.43/−15.90 dB。
- 正式归档覆盖 6 个实验 ID。失败运行、负向结果、检查点 ID 和校验值随公开结果保留。Web 主页与实验索引、传统及神经实验详情均实测 HTTP 200，浏览器脚本语法检查通过。最终测试 67/67 通过，20.96 秒。
- 清理源码和测试中的可重建字节码及 pytest 缓存，并删除本轮图表字体缓存与训练临时启动脚本，共清理 15 个缓存目录（249,174 逻辑字节）。数据索引、原始数据、正式测试源码、模拟 RIR 缓存、Smoke/Pilot 分片、完整运行与本地检查点保留。
- 出版前将公开 CSV 行尾规范为 LF、SVG 去除行尾空格，重复导出主传统实验保持同一目录和索引。重新执行 67/67 测试通过，19.56 秒。归档共 6 个实验、12 次运行和 52 对 PNG/SVG，最大单文件为 1,247,525 字节的主逐场景表。
- 本地代码及公开档案已提交。Git 暂存检查通过，完整数据、检查点和本地运行保持在忽略路径。HTTPS 推送因当前终端缺少 GitHub 认证而失败，SSH 批处理探测超时，远端 main 复查仍为 `a61979b844f5a6953c6c4e5ac14878d39c63fd24`。

### 2026-11-29｜Web V2.0 与统一平台启动

- 从本地 eb3d216 开始，原始数据、归档与权重未修改。保留原单区调试页在 /legacy。新版使用原生 ES Modules、共享 CSS、SVG 图表与 Python HTTP API，接入六个独立地址。Context7 查询了 Playwright 验收用法。此前指定的四项额外写作与规划 Skill 在当前目录中仍未发现。Cloud Desktop Skill 用于确认浏览器验收方式，实际执行为本机可重复的 Playwright/Chromium。
- 场景页读取真实 Pilot HDF5，按现有阵列几何与生成器规则显示仿真说话人。试听 PCM-16 使用各信号统一增益 0.25。实际浏览器验证同一 test-000000 的五种布局、8 MIC 四算法及检查点、2 MIC 的 M9/M8 与四区输出、独立 Reference、播放与暂停、拖动和 A/B 时间位置保留，以及真实波形和 0–8 kHz 频谱。CPU 推理复用了现有科研接口，输出缓存在 runs/web-v2-preview。
- 实验页读取正式数据，支持筛选、复跑、热力图、指标切换、逐场景分页、图表查看及下载。训练页显示历史 L1、检查点与项目活动状态，新增原子状态快照。历史未记录的验证指标和训练试听不构造。系统页展示物理 GPU 与项目训练状态。新快照只在未来实际训练中产生，本轮未运行 GPU 训练或正式生成。
- main.py 默认启动 127.0.0.1:8000 和可选的本地 TensorBoard 6006。使用 zxw 的绝对解释器路径从 /tmp 启动，无 PYTHONPATH，等效于编辑器直接运行文件。未在 VS Code 图形界面点击运行。另实测空闲端口启动、重复运行复用、外部端口冲突、Ctrl+C 关闭测试实例且原 Web/TensorBoard 仍可访问。默认端口最终均实际可达。
- Chromium 在 1440×900、1920×1080、700×900 和 1280×720 验证六页无横向溢出。截图 18 张保留在 runs/web-v2-acceptance/screenshots。实测打开和刷新页面、训练刷新、归档图表与 CSV 下载，控制台无错误。Python 完整回归 69/69 通过，20.91 秒。清理 20 项可重建的浏览器安装、字体、字节码或临时服务文件，保留截图、诊断启动日志、试听缓存与正式科研产物。
- 本轮提交后尝试推送 main。HTTPS 返回当前终端缺少 GitHub 用户认证，远端 SHA 实际复查仍为 a61979b844f5a6953c6c4e5ac14878d39c63fd24，Web V2.0 与前序本地提交等待可用认证。

### 2026-11-29｜B06-V2 与 SpatialNet-small CPU 接入

- 起点为干净的 ccb97eb，远端 main 同 SHA。此前已停止的 SpatialNet 任务只留下 Git 忽略的 NBSS 源码快照，没有代码修改或训练产物。zxw 环境的 CPU 可用集合为 0–63，cgroup v1 CPU 和内存无额外限额，开工时约 77 GiB 内存可用、2.7 TiB 磁盘可用。每个生成 worker 使用单线程 BLAS/OpenMP，PyTorch 与全部验收进程屏蔽 CUDA。未重复安装此前未找到的 Skill。Context7 核对了 PyTorch STFT/ISTFT 与复数表示。
- 完成 V2 独立开发版本及正式冻结门槛测试。V1 分片及 EXP-0001 至 EXP-0006 保留。V2 实际保存逐场景口部和公开阵列几何、占用及活动、实际重叠、噪声素材/原始通道和独立传播点，使用 M0 主参考及全通道一致增益。1–4 人主体与 V1 共享开发语音池，各 V2 版本按集合嵌套。五人不强行分区。独立诊断覆盖第五人只进入混合、同区双源和空区零值。房间尺寸和吸声是仿真设定，未宣称真实车型或实测 RT60。
- Smoke V2 为 100 场景、559,974,198 字节、24.62 秒。Pilot V2 为 1,000 场景、5,597,938,568 字节、168.77 秒、5.93 场景/秒。两批全部通过分片回读，续跑新写 0。跨 4/8 worker 的 Smoke/Pilot 六个固定事件的 Mixture、M0、M9、活动及除 RIR 用时外的元数据逐值一致。Pilot 以 1/2/3/4 人计为 145/184/183/488，语种中文/英文/混合 346/380/274。平均重叠 52.43%，活动 86.62%。最大 SNR 误差 4.95e-7 dB，最大加性误差 2.39e-7。实际跨集合说话人、资源路径、噪声组和 RIR ID 交集为零。Pilot 重新渲染的噪声分量来自 CAVEMOVE 1,034、McVAMPIRE 108 和 DNS 6，允许每场使用两个分量。详见 EXP-0007 和 EXP-0008。
- EXP-0009 实测标准中轴两麦的镜像自由场响应差为 0。带扰动对照出现非零差异。一次代表性 RIR 冷写入 0.340 秒，热读取 0.00195 秒，缓存 210,060 字节。无噪双源自由场的 DAS 为 7.50 dB，Identity 为 0.068 dB。四源鞋盒条件下 DAS 为 −5.59 dB，Identity 为 −5.22 dB。真值噪声 Oracle 仅用于归因诊断。
- EXP-0010 至 EXP-0012 以各版本验证集前 12 事件作小规模对照。V1/V2 发射内容与活跃目标数不同，属于描述性对照。V2 在公共 M0 的 8 MIC Identity/DAS/MVDR 分别为 −2.43/−9.18/−10.60 dB，2 MIC 为 −10.39/−12.61/−11.38 dB。同一批 V2 事件使用原生 M9 后，2 MIC 为 −0.88/−8.14/−7.61 dB。跨参考的变动不能作为统一排行榜。
- EXP-0013 对 SpatialNet-small 验证 CPU 短波形、四区输出、活跃及空区损失、有限梯度与存取检查点。参数量 1,589,688，实际输入 2048 样点，输出 [1,4,2048]，往返最大绝对误差 5.22e-8，重载输出最大绝对差 0。另使用训练 CLI 在 CPU 完成一次 0.128 秒片段优化与重载，仅用作接口检查。未训练诊断试听九路 PCM 通过 Range 206 请求验证，正式模型选择排除该随机权重。没有正式训练或 GPU 运行。
- 完整 Python 回归 73/73 通过，44.58 秒。网页静态模块语法检查通过，临时 HTTP 服务分别验证 V2 真实几何、活动标签与独立试听。未中断其他用户服务。开发代码推送初试返回 HTTPS 缺少 GitHub 用户认证。
- EXP-0014 完成 Small V2 的 8,000/1,000/1,000 共 10,000 场景，500 个 HDF5 分片，47,145,078,069 字节。初期 8 worker 遇共享 I/O 等待，终止本次生成进程组，保留 2,000 个已原子发布的场景，改 4 worker 续写 8,000 个。自配置落盘至生成结果写出的约 25 分 35 秒，续跑阶段 1,268.24 秒。独立全量回读耗时 10.01 秒，重写 0 场景。Small 的 1/2/3/4 人场景为 1,250/1,898/1,903/4,949，平均活动 87.20%，重叠 52.56%，最大 SNR 误差 5.18e-7 dB，峰值 0.985。跨集合实际身份、语音路径、噪声组及 RIR ID 交集为零。
- 清理已完成接入的临时上游源码和可重建字节码缓存 14 项，另清理本次降并发留下的 8 个未提交分片临时目录及一个图表缓存。保留 V1/V2 分片、本地正式诊断音频和检查点、原始数据、日志及已有有效 RIR 缓存。正式 60,000 场景未启动，待确认冻结资源、麦克风与口部空间设计、真实声学验证及参考协议。

### 2026-11-29｜V2 数据生成与 SpatialNet 可读性整理

- 将 V2 单场景生成中的口部位置、说话活动及噪声采样拆为独立步骤，保留随机数调用顺序。明确 M0 功率标定、静音区及波形完整性检查的变量语义。训练数据读取改用显式的裁剪样点和活动帧边界，SpatialNet 整理频谱变换维度和固定四区损失的中间量。
- CPU 回归 73/73 通过。与重构前的 HEAD 比较，9 个真实 V2 场景的波形、参考、活动和除 RIR 用时外的元数据，6 个裁剪样本，以及 SpatialNet 的前向输出、损失和损失梯度均逐值一致。

### 2026-11-29｜源码中文注释

- 将源码及验收脚本的英文说明性注释和文档字符串改为中文。重点说明说话人分组、正式资源预留、比例取整、录音级防泄漏，以及 DAS/MVDR、参考麦时延补偿和 SpatialNet 的张量布局。保留第三方许可证、代码标识符和工具指令。
- 本次只调整注释及文档字符串，保留工作区中此前的可读性整理。CPU 回归 73/73 通过。

### 2026-12-02｜B10-B SpatialNet-small 单卡冒烟和训练启动交接

- 起点为干净的 `6c972774a5656d33df45b29b357be7e6e109705d`，GitHub main 复查同 SHA。复核 NBSS `cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e` 适配、物理 M0 监督与固定四区损失。实际核验 Pilot 的 40/5/5 分片含 800/100/100 个场景，Small 的 400/50/50 分片含 8000/1000/1000 个场景。两个版本均按实际清单校验 `f0e3947207807cbcda7f0139fdcbb936d354684b082b8e85d65e69b467f93774`，共享开发划分。Small 的 128 个固定验证样本覆盖 1–4 人、中文/英文/混合、六档 SNR 和无噪声条件。
- NVIDIA Skill Finder 的 CLI 目录查询超时，改用 NVIDIA 公共 JSON 目录核对，未发现需要本任务补装的专用技能。Context7 核对了 PyTorch BF16 autocast 和 GradScaler 接口。Planning with Files、Hindsight Coding Agent、Anti Defensive Writing、Shuorenhua 未在当前可用技能中找到。沿用既有审计和实验索引。
- 训练新增累计更新步验证与原子 latest 检查点、最低固定验证 Loss 的 best 检查点、配置化稳定分层验证、时间预算与 SIGTERM/SIGINT 安全停止。保留逐步检查点标识、完整恢复状态和 CNN 原学习率行为。SpatialNet 每完成一个 epoch 才衰减。复用既有 Web 训练面板、CSV 与 TensorBoard。历史场景试听链接按归档模型名生成。
- EXP-0015 包含一次空 SNR 分层失败、一次 8 步 GPU Smoke、一次 30 步单样本诊断。Smoke 的更新及检查点重载通过，首次公开包因本地路径字段被拒，原始证据留在本地，按公开检查点 ID 修正后封存。Smoke 只使用 `81:00.0` 的 RTX 3090，CUDA 可见设备为 1，BF16、batch 2，分配峰值 8.56 GiB，耗时 35.58 秒。固定 8 个验证场景 SI-SDR −30.00 → −15.76 dB，SI-SDRi −21.68 → −7.44 dB，空区功率 0.004054 → 0.008756。单样本诊断活跃区 SI-SDR −25.43 → +10.08 dB，空区功率 0.005386 → 0.001203，终点 FL/RR 投影增益仍为负。详见 [EXP-0015](../experiments/neural/spatialnet/EXP-0015_spatialnet-gpu-smoke/README.md)。
- 用户随后选择自行启动下一阶段。Pilot 100 步和 Small 1000 步均尚未启动。训练、恢复、评测及试听的启动方式见 [ENVIRONMENT.md](ENVIRONMENT.md#b10-b-手动启动-spatialnet-small)。本轮 GPU 任务已退出。
- 完整回归 75/75，20.70 秒。当前终端代理会拦截测试中的本地 HTTP 请求，配置 loopback 直连后全量通过。另用归档的 best-8 在 CPU 经 Scene Explorer 通路渲染 Pilot `val-000000`，验证 M0、四区参考和四区估计共 9 路 16 kHz PCM，统一增益 0.25。产物留在本地。

### 2026-12-02｜B11 自主训练控制台与按需归档

- 从干净的 `00283184812d96c20047a3e85dfdccb6ef67fc5e` 开始，核对远端、数据、历史运行、检查点及 EXP-0001 至 EXP-0015。确认工作台支持的五个数据版本，GPU 0 的 UUID 仍为 `GPU-7f040569-721e-9aa7-4212-bac3dbad1823`，PCI 地址 `00000000:81:00.0`。两次查询该卡为 1 MiB、0%，GPU 1 有其他负载。本轮使用 CPU 与模拟设备状态验收，Pilot 100 步和 Small 1000 步均未启动。
- Planning with Files、Hindsight Coding Agent、Anti Defensive Writing 和 Shuorenhua 未在可用技能中找到。Context7 核对 CPython POSIX 会话及文件锁描述符传递。NVIDIA Skill Finder 使用官方公共目录，沿用现有 CUDA 驱动。参考 Cloud Desktop 技能，使用 Chromium/Playwright 在隔离工作区验收。浏览器依赖仅解压到本地临时目录。
- CLI 与网页复用训练配置。独立进程通过磁盘状态和实际进程身份恢复。工作台停止通过包含运行标识的文件请求进入与 SIGTERM 相同的优化器更新边界。新训练以香港时间命名，默认保留 latest.pt 和 best.pt。续训创建新目录。旧路径和归档引用保留。
- 运行结束进入待处理，用户可按需正式归档。正式结果保留实际指标及配置，附加权重绑定独立校验引用。缓存键包含数据、算法、源码及检查点哈希，缓存清理、丢弃及历史权重清理均有预览或显式选择。实际生产目录仅盘点，未执行历史删除。
- 盘点记录原始数据 43.96 GB，Smoke/Pilot/Small V2 分别 0.57/5.60/47.15 GB，RIR 缓存 0.63 MB，检查点 84.79 MB，正式实验 20.03 MB，可重建试听缓存 52.30 MB。扫描列出 45 个历史目录和 6 组内容相同的图表或音频。12 个检查点文件中，`baseline-e3d7deb78b6b4328a370e69a6b0a5aa0` 下的 best-1.pt 和 step-1.pt 为人工复核候选，合计分配占用 38.85 MB。盘点清单保留于本地 `runs/b11-verification/storage-inventory.json`。
- 全量 Python 回归 79 项通过。隔离 Chromium 实测选模型与数据、修改参数、启动 CPU 训练、刷新与服务重启、停止、续训、查日志、正式保存、播放四区输出、CPU 评测、丢弃及缓存清理。验收删除只作用于临时测试目录。正常入口验证了旧版占用 8000 时新版尝试 8001，旧服务保持原状。

### 2026-12-02｜B11-UI 麦克风标注与混合通道试听

- 场景试听依据接口返回的逐场景几何与阵列通道显示物理编号。俯视和三维视角按前后排横向展开编号并用引线定位。灰点可通过开关显示编号。橙色圆环标出试听通道，Ref 标出当前评价参考。2 MIC 的 M9 是阵列原生参考，公共 M0 仍用于四区评价。
- 图中点击、键盘和试听下拉框共用通道选择。切换时延续播放位置，旧波形请求晚到时保留当前通道波形。试听联动使用现有混合音频 GET 接口，四区估计、指标与检查点继续使用原有路径。
- 使用独立缓存运行 Chromium 和真实 Pilot V1/V2。五种布局的两种视图均通过标签位置和重叠检查，V2 麦克风坐标与场景接口逐值一致。浏览器验证双向联动、播放时间、波形更新、通道切换期间仅发送混合音频 GET，以及四算法、检查点、四区试听和指标。Python 回归 79 项通过。验收使用 CPU，历史实验和权重保留。

### 2026-12-02｜B12 历史清理与 SpatialNet 连续训练

- 起点为 GitHub `5922cb263e276228bb78e5906bc0b422ad2f6a4e`。本地已有 EXP-0016 和对应索引变更，保留原 Stage 01 归档文件。当前可用技能清单及本机技能路径未提供 Planning with Files、Hindsight Coding Agent、Anti Defensive Writing 或 Shuorenhua。
- 核对所有本地运行、公开归档、检查点内容和内部恢复状态、TensorBoard、试听、派生图表及项目缓存。清除 25 个 Scene Explorer 数组缓存、18 个已完成网页验收截图、9 个可重建的 GPU Smoke 试听 WAV、78 个由保留指标重新生成验证过的开发图表，以及 5 个无引用的冗余检查点文件。四组独立检查点的序列化哈希不同，但模型、优化器和随机状态逐值一致。第五个文件与 GPU Smoke 的 latest 为同一 inode。
- 共清理 135 个普通文件，释放文件分配块 100,651,008 B。清理窗口内文件系统可用空间增加 100,691,968 B。清理前后快照为 runs 379→327、checkpoints 19→14、experiments 369→291，后续另写本地核对报告。实际候选路径、字节、引用方、去重依据和快照保存在 Git 忽略的 `runs/b12-verification/`。保留全部数据、分割、TensorBoard、诊断主记录和已引用或需要确认的训练权重。
- EXP-0002/0003/0005/0006/0007/0010/0013/0015 标为开发验证，编号、运行数据及失败和负向结果可查。保留 EXP-0001/0004/0008/0009/0011/0012/0014/0016 为科研档案。工作台默认列科研档案，开发文件和说明见 [开发验证记录](../experiments/DEVELOPMENT.md)。
- 系列 `2026-12-02_SpatialNet-small_8MIC_PilotV2` 的 Stage 01 为 EXP-0016 中的 0–100 步。Stage 02 从同一运行的 latest 恢复，父权重校验为 `a8e3f07add382c5717e173990e0b7adc04d94c1d74cab8c0eb24a4c4c6ac33f1`。实测新增 300 步，累计 400 步、1 Epoch。累计验证步 0/100/200/300/400，边界初验只在预览中合并。400 步 BF16、batch 2，Val Loss 1.46039，SI-SDR −1.91578 dB，SI-SDRi +3.99707 dB，空区功率 0.009170，LR 0.000990，PyTorch 峰值分配 9,196,405,248 B。400 步及其独立 12 场景评测保持待处理。保存预览可确认加入 EXP-0016 并选存 best/latest。
- 核对两份 400 步权重均为 Step 400、Epoch 1，优化器及调度器可读。实际通过单场景 CPU 四区 WAV 试听和 CPU 评测，续训配置从 Step 400 规划新增 1 步。未启动 GPU 训练。工作台验证连续阶段、正式与开发切换、追加前预览、存储引用和续训配置，隔离归档回归验证追加后可只从公开档案恢复系列及历史。
- 完整 Python 回归 80 项通过。Chromium 验证真实 400 步系列及六页工作台，并在独立 CPU 工作区执行阶段追加、服务重启、试听、评测与清理回归。26 个项目 Markdown 文件的相对链接目标通过检查。

### 2026-12-02｜B13 统一实验归属与增量评测

- 起点为干净的 `79c0b7b9008e51165144d6530c5da5af091cbe83`，远端 main 同 SHA。已重新查找 Planning with Files、Hindsight Coding Agent、Anti Defensive Writing 与 Shuorenhua，当前技能环境未提供。
- 将原 Stage 02 的训练发布包追加至 EXP-0016。Stage 01 原有文件逐字节保留，档案索引仍登记同一实验编号。两份历史 CPU 评测从本地封存包迁移，核查各自权重 SHA-256、分割、公共 M0、8 路物理通道、12 个实际验证场景和逐场景/逐区域覆盖。两份原始评测均为 `val-000000` 到 `val-000011`，每算法 48 行。旧包未记录分片摘要与 CPU 型号，分别标记为迁移时采集和未记录。原始封存包留存，迁移脚本复跑通过。
- 100 步模型的原始 SI-SDR/SI-SDRi 为 −6.058004/−3.624450 dB，空区功率 0.0487860529，CPU RTF 2.529476。400 步为 −2.871823/−0.438268 dB、0.0171040566、2.512172。传统算法除各自 RTF 外的数值逐值一致，三组评分对象跨阶段共享，两个历史评测保留不同的原始计时。
- 增量评测按真实条件建立稳定 ID。已完成结果直接复用，缺项优先使用预测缓存。补算只增加缺失数值；基础指标超出容差时保留独立修订。相同条件的任务通过文件锁串行检查现有经典基线结果，结果对象先写入，再原子发布修订。已归档训练后续阶段自动追加并保护续训权重；本地可选附件仍独立保存。
- Chromium 在隔离档案副本打开真实 EXP-0016 的 400 步最佳模型，补算同一 12 场景 STOI。同一评测 ID 从修订 1 自动刷新至修订 2。神经模型 STOI 0.6661098309，31 个有效区域，17 个不适用区域，失败 0。原基础指标和 RTF 与修订 1 逐值一致。清空预测的实际路径和已有预测的再次验收均通过，再次提交完整请求复用同一修订。正式历史档案保留 STOI 与 PESQ 待补充。验收记录位于 `runs/b13-verification/`。
- Chromium 六页回归及独立 CPU 工作区的训练、服务重启、自动追加、附件、实验内评测和缓存清理通过。本轮未启动 GPU 训练，保留现有检查点、数据和旧运行。
- 完整 Python 回归 90 项通过，新增覆盖包括真实迁移、检查点与分片变化、预测命中与丢失、传统算法复用、显式复评、数值漂移及模拟写入失败。27 个项目 Markdown 文件的相对链接目标通过检查。

## 2026-12-03 B14 长训练归档修复与 EXP-0017 恢复

- 工作区基线和当时训练代码均为 `25a80fa1d122668cf6f121fe19aa4c07c1ca49dc`。训练使用 `small_v2`、8 MIC、SpatialNet-small、BF16。数据划分 SHA-256 为 `f0e3947207807cbcda7f0139fdcbb936d354684b082b8e85d65e69b467f93774`。恢复使用原配置、128 个固定验证索引、训练设备环境和运行时间。Planning with Files、Hindsight Coding Agent、Anti Defensive Writing 和 Shuorenhua 在实际会话的可用技能、配置路径和本地项目中未找到。B14 实施与验收进度记录在此。
- 原始运行 `2026-12-02_185510_SpatialNet-small_8MIC_small_v2_108000steps_e74257e8`。控制台实测回溯为 `workbench/jobs.py:486 worker → training/train.py:113 train → training/train.py:456 _train → datasets/generate.py:381 create_run → experiments/__init__.py:195 seal_run → :56 _read`。最终检查点先通过训练进程内重载一致性校验，随后 13,704,090 字节的训练历史触发 5,242,880 字节的公开文件限制。CSV 有 108,056 行（含表头），其中训练 108,000 行、验证 55 行。SHA-256 为 `6eb662002c8dfc81274beda9648fadf619350512497fec9bc4632ed850b2aea3`。
- 保存原始 CSV、TensorBoard、控制台、原 job/progress、未封存包和父阶段，以及对应权重的独立副本至 `runs/<run_id>/b14-recovery/original/`。同目录保存 `SHA256SUMS` 和逐文件、逐场景 CPU 验证结果 `validation.json`。未封存包独立保留在 `b14-recovery/unsealed-publication/`。本次训练状态修复后保留故障信息和原始现场。历史训练阶段和评测保留原位。
- 项目 `load_model` 在 CPU 严格载入参数。latest 为 120000 步、30 Epoch，19,449,149 字节，摘要 `85031da06503e0fd7ac4558921bfef8c836670caadd9670270a546d3fc9d772e`。best 为 116000 步、29 Epoch，19,446,205 字节，摘要 `0230e51c1864896c9fe3d3095937137e18692c7f07c3fa43239a01381e685fb9`。均包含 optimizer、scheduler、scaler 字段和 Python、NumPy、Torch CPU/CUDA RNG。20k、40k、60k、80k、100k 和 120k 的 keep 权重全部按内部步数核验。末步 keep 与 latest 摘要一致。直接父 latest 为 12000 步、3 Epoch，SHA-256 `dce7449dde6ac0350754c03149712c31680af26b878b391c5c64897dff33ca61`，与启动记录和父正式档案一致。
- 修复后发布历史为 137,437 字节。EXP-0017 包含四个连续阶段，累计 120000 步、30 Epoch，合并有 79 个真实验证节点。12000 边界展示一次，阶段原记录仍保留。重复恢复确认同一实验号和阶段。工作台 CPU 试听读取了 120000 步权重的四路 96,000 样本 WAV。续训计划从累计 120000 步起算，未启动训练。120000 步权重经 CPU 在 1 个真实验证场景完成正式增量评测，自动归入 EXP-0017 的 `EVAL-cd5aa87452a22e2d0fd89f90faf1ee69cef451e9af356a40c9b8e48dc5f34c86`，执行 ID 后缀 `5923e490`。
- 使用 latest 对固定验证索引的前 16 个真实场景进行全长 6 秒 CPU 诊断。模型参数及四区浮点输出未发现 NaN/Inf。下表中的增益和 RMS 统计仅含活跃区域。峰值和削波统计含全部 16 个场景。百分数为样点比例。

| 区域 | 活跃数 | 有符号增益最小 / 中位 / 最大 | 绝对增益 P10 / P50 / P90 | 负增益 | RMS 比 P10 / P50 / P90 | 浮点最大峰值 | WAV 削波均值 / 最大 |
| --- | ---: | --- | --- | ---: | --- | ---: | --- |
| FL | 13 | 18.53 / 21.00 / 22.06 | 20.02 / 21.00 / 21.35 | 0% | 20.41 / 21.04 / 21.46 | 17.77 | 0.86% / 7.08% |
| FR | 14 | −24.23 / −23.90 / −22.13 | 23.42 / 23.90 / 24.18 | 100% | 22.82 / 24.08 / 24.27 | 16.70 | 1.48% / 8.33% |
| RL | 14 | 23.68 / 24.60 / 25.46 | 23.84 / 24.60 / 25.01 | 0% | 24.42 / 24.83 / 25.61 | 9.75 | 0.17% / 1.32% |
| RR | 13 | −29.74 / −28.99 / −26.94 | 27.93 / 28.99 / 29.47 | 100% | 28.93 / 29.24 / 29.64 | 11.24 | 2.96% / 45.41% |

真实训练日志末次验证线性投影均值为 FL 20.8369、FR −23.7852、RL 24.6138、RR −28.2557。全长 CPU 样本的幅度和极性在浮点模型输出已出现，统一 0.25 增益后的 PCM-16 转换进一步产生削波。保留训练权重、损失、冻结划分及评测协议。

- TensorBoard 原始事件文件为 36,716,536 字节，读取到 55 个验证节点。末步标量与 CSV 在 TensorBoard 单精度范围内一致。原始末步 Train Loss −21.505400、Val Loss −19.815842、Train SI-SDR 21.524501 dB、Val SI-SDR 19.744168 dB、Val SI-SDRi 26.763072 dB、空区功率 0.000406758、学习率 0.0007397004、CUDA 峰值分配 9,196,405,248 字节。两份权重各含 294 个 Adam 参数状态，BF16 的 scaler 字典为空，scheduler 分别在 Epoch 30 和 29。恢复副本通过清单复核，8 份当前运行权重的清理预览均为受保护。
- 验收通过 97 个 Python 测试，覆盖 120k/360k 合成历史、连续阶段、发布与归档失败重试、摘要去重、异常记录和检查点保护。通用六页、隔离 CPU 训练控制台及真实 B14 Chromium 验收通过。B14 检查 79 个验证节点、100 行明细分页、best/latest、续训计划和四路 WAV。补充评测所选单场景的活跃区 SI-SDR 为 29.7296 dB、SI-SDRi 为 14.7109 dB。

## 2026-12-03 B15 科研实验目录

- 基线为 `e9c4d4b6e6ed0417acf33b17d8ac2ea881d7511c`。重新 fetch 后 `main...feat/web-v0.1-b` 的左右差为 35／0，旧分支可直接整理，无需合并。终端 HTTPS 缺少写凭据。指定的 Planning with Files、Hindsight Coding Agent、Anti Defensive Writing、Shuorenhua 在可用技能及本机路径中未找到。已读取 NVIDIA Skill Finder，CLI 查询未取得条目，改用 NVIDIA live catalog 查阅，使用项目的设备识别逻辑完成权限控制。
- 以正式科研情况复核 17 项历史档案，9 项进入可编辑科研目录，8 项开发验证集中见 DEVELOPMENT。文章与历史索引保留原内部编号。验证结果、配置、分割哈希和权重均沿用原档案。移除旧 EXP-0017 总说明与首阶段说明中的整段机器字典，迁移副本存于本地 B15 恢复目录。
- 本机 8000 实测仍在服务旧版 ZonePick，其 health 缺少控制台能力，`training-settings` 与 `training-attachments` 均返回 404。新前端由文件实时加载时与这套驻留后端不匹配。B15 启动选择 8001 并在 health 报告版本。Browser/Network 的历史断连没有完整日志，未将其归因于未经复现的 SSH 断线。真实最佳和最新权重在新工作台通过 CPU 推理、WAV 分段读取、播放与五类附件保存。
- GPU 实测发现两张 RTX 3090，GPU 0 经 PCI 与 UUID 授权，GPU 1 显示为未授权。模拟环境核查映射和互斥，未启动 GPU 训练。B15 缓存清理仅处理核验后可重建的 44 个单链接数组，释放 118,452,224 字节。
- Python 全量回归通过 101 项。通用 Chromium 六页与隔离 CPU 训练控制台通过。真实 B14 曲线的累计步轴为 0、20k、40k、60k、80k、100k、120k，保留 79 个去重验证点，支持 Epoch、阶段、步数及阶段日期范围。真实权重输出和保存后别名的 SHA-256 与 B14 清单一致。
- 终端执行旧分支删除被 GitHub HTTPS 认证阻止。当前连接器缺少删除 Git 引用的接口，因此保留该远端分支。

## 2026-12-03 B15.1 双 GPU 授权与 CPU 评测进度

- 以 `972f41782958ddc1b40763e984918829ca55b7c5` 为起点。确认已有两份未跟踪正式评测修订及两份指标对象，回读校验后随代码归档。未找到 Planning with Files、Hindsight Coding Agent、Anti Defensive Writing、Shuorenhua。NVIDIA Skill Finder 的 CLI 目录查询超时，已回退到官方目录。浏览器验收使用 Cloud Desktop 技能和现有 Chromium。
- 两张 RTX 3090 均通过 UUID 与 PCI 地址授权。GPU 0 为 `GPU-7f040569-721e-9aa7-4212-bac3dbad1823`（`00000000:81:00.0`），复查 1594 MiB、41%，占用中。GPU 1 为 `GPU-8b6cacb2-49d3-e8d3-74ae-d9b75aa6168b`（`00000000:C1:00.0`），复查 1 MiB、0%，空闲。本机授权文件仍由 Git 忽略。模拟核对两张卡的单卡计划、跨卡任务互斥及物理 GPU 1 映射逻辑 CUDA 0。本轮未启动 GPU 训练。
- EXP-0017 的 120000 步最新权重任务 `43faf9e6` 实际评测 Small V2 验证集 `val-000000` 至 `val-000127`，共 128 场景，修订 1 已成功归档和回读。116000 步最佳权重任务 `c355e892` 同样覆盖 128 场景。两份结果均包含 STOI 和 PESQ-WB。确认生产评测结束后重启 8001，8000 和既有 TensorBoard 保持运行。
- 评测 worker 将实际场景事件汇入运行目录的原子进度文件。重复使用正式记录、预测缓存、指标补算、归档和异常均有独立记录。完整 Python 回归为 104 项通过，另有 11 项子测试通过。Chromium 使用隔离归档和 2、3 个真实 Small V2 场景，验证刷新恢复、历史范围与提交参数独立、完成自动选中和 100% 的归档边界。运行中与完成截图保存在本地 `runs/b15-1-verification/screenshots/`。

## 2026-12-04 UI 设计规范

- 安装社区维护的 `apple-design` Codex Skill，固定至上游提交 `0387580473df697d1de037987f7ca94c9564cf72`。安装后核对入口文件和配套参考资料与该版本一致。在 `AGENTS.md` 登记后续 ZonePick UI 设计及评审的使用约定，按 Web 工作台场景应用 Apple HIG。

## 2026-12-04 B16 工作台验收

- 起点为 main `c93a105e7c420c924a465c19b56138dc116305d9`。工作区原有 AGENTS 和本文件的设计 Skill 登记。读取本机 Apple Design Skill 入口及指定参考资料，按 macOS 的长时桌面工作、侧栏导航、键盘输入和渐进披露应用到 Web。重新搜索 Planning with Files、Hindsight Coding Agent、Anti Defensive Writing 和 Shuorenhua，未在本机技能目录找到。该轮未更改 GPU 设备驱动或权限，未加入第三方前端依赖。
- 实施顺序为复现旧界面和保存截图、接通组和权重身份、改造工作台与时间序列、使用隔离 CPU 数据和真实存档回归。正式编号和旧路径继续读取。核对 9 项正式科研、8 项开发验证、120000 步 4 阶段、79 个去重验证点，以及该系列 15 条可读模型索引的文件摘要。其中包含 116000 步 best、120000 步 latest 和 6 份 keep。
- 前端统一浅色、深色、密度和控件变量，减少重复标题和装饰，增加模型库、任务中心和组配置。首页按日期选择实际训练运行并显示配置中的损失。场景试听优先验证集，B 侧对同算法仍需独立选择检查点。取消根据列表顺序挑选模型。
- 训练趋势默认按照视图宽度保留窗口内首尾及极值。每个原验证节点继续保存在数据层。阶段过滤与范围分页可并行读取多个原始 CSV。原始日志缺失时按阶段报告，窗口均值保持独立图例。训练配置保留默认 L1 0.1。预训练读取同一打开文件的期望 SHA-256，保留源模型参数和来源步数，新系列使用自己的优化器、调度器和步数。正式增量评测复用现有工作流程。已核对 B15.1 与 B16 的 SpatialNet 前向代码逐字节相同，兼容映射只适用于已核对的完整源码摘要。
- Chromium 记录旧版六页、B16 七页和 1440、1920、760 像素布局，包括浅色与深色。真实 120000 步主训练图由 4003 个圆点、8036 个 SVG 子节点改为 522 个折线代表点、0 个圆点。360000 与 1000000 点前端合成输入分别渲染 800 点、24 和 26 个 HTML/SVG 节点，生成图表约 12 KB，耗时约 282 ms 和 643 ms。两个合成 CSV 的末段 500 行 API 各传输约 27 KB，测得约 1.48 和 3.93 秒。后者仍需扫描 CSV。真实图表、浏览器截图、测试日志及合成历史留在 `runs/b16-verification/`。
- 隔离浏览器创建组、选择明确来源、预览、执行 1 个 CPU 优化步、归档并从模型库回读。用真实 Small V2 `val-000000` 的 116000 与 120000 步模型完成 A/B，得到不同的 192044 字节 FL WAV，刷新后保留 B 侧选择。在独立归档副本串行执行相同单场景的双模型评测，第二次提交复用两份结果。未启动 EXP-0010 正式训练，未运行 128 场景新评测。原基线权重、原结果和原始日志保持原位。

### Apple Design 八原则检查

| 原则 | 旧版检查结论 | 本轮处理与证据 |
| --- | --- | --- |
| Purpose | 存在问题。首页突出数据规模和多条曲线，缺少直接定位权重的入口。 | 增加导航和常用操作，使用具体训练运行的真实损失。 |
| Agency | 存在问题。B 侧同算法可能沿用 A 侧权重，旧曲线只能读取一个阶段末尾观测。 | 独立模型选择及刷新恢复，提供多阶段区间与分页。 |
| Responsibility | 存在问题。首页固定 L1 容易误读，初始化缺少可追溯的权重身份。 | 训练源 SHA-256 校验，组配置锁定，记录预训练来源。 |
| Familiarity | 符合。六页已有稳定侧栏和常见表单控件。 | 延续路由和控件行为，中文标题使用一致层级。 |
| Flexibility | 存在问题。旧版只有浅色主题，大量图表标记限制缩放。 | 增加主题与密度偏好，检视三种窗口宽度，范围输入仍可键盘操作。 |
| Simplicity | 存在问题。各页面重复双语标题和装饰性车图。 | 使用简化标题、模型易读名和按需展开的技术信息。 |
| Craft | 存在问题。真实 120000 步训练图有 4003 个圆点。 | 像素宽度相关的代表点、独立验证样式、可下载原始数据页。 |
| Delight | 存在问题。旧界面装饰面积较大，核心权重操作需要查阅运行 ID。 | 状态反馈、复制配置、场景与模型快捷入口，视图以科研操作组织。 |

- 待补验收包括实验组曲线叠加、跨模型逐场景配对统计和分位数、正式幅度指标批量归档、显式用户固定快照、全局任务中心完整重试流程、图表可配置平滑和完整的文字缩放及辅助技术审查。
- 完整 Python 回归为 107 项及 11 项子测试通过。旧版 8001 绑定 B15.1 的原始静态资源，B16 通过 `main.py` 在 localhost 8022 提供本地验收。待补项尚未通过完整交付门槛。

## 2026-12-04 B16.1 实验组配置与模型库

- 基线为 `fad74f00a80dfdf516cebf0a1ee36e8a3fcd091d`。读取 Apple Design Skill 的布局、组件、无障碍及原则文档。沿用 B16 导航与视觉变量。通过紧凑记录、按需展开、键盘原生控件和分离的具体权重详情落实任务优先、用户可控、来源透明、沿用惯例、适配窗口、减少重复、可核验图表和及时反馈。Planning with Files、Hindsight Coding Agent、Anti Defensive Writing、Shuorenhua 未在本机技能目录找到。
- 在本地找到已有且尚未运行的 EXP-0010 A/B 组。原值为 LR 0.001、100 步、100 步验证间隔、100 个固定验证场景、300 秒。确认原组配置按原值可以通过后端计划，历史截图的具体提交请求未保存。复现保存条件与表单不同时的拒绝路径，并增加逐项实际差异。组控制台加载保存条件，组内禁用普通快速预设覆盖。按附件确认的计划更新原组为 LR 0.0001、1000 步、200 步验证间隔、128 个固定验证场景、1800 秒。两组真实后端计划均从内部 Step 116000、SHA-256 `0230e51c1864896c9fe3d3095937137e18692c7f07c3fa43239a01381e685fb9` 初始化，累计步数从零计，A/B 仅 L1 0.1 / 0.5 有差异。组 ID 保留，改前和计划响应保存在本地 `runs/b16-1-verification/`。
- 模型库现场读取 2 个独立系列、22 个检查点文件 ID，聚合为 19 条展示权重。EXP-0008 为 7 → 6，EXP-0009 四个连续阶段为 15 → 13，均保留实际文件身份。EXP-0009 的 116000 步 best 与 120000 步 latest 分别对应 `0230e51c1864…` 和 `85031da06503…`。120000 步 latest 和 keep 核验同一 SHA-256。不同摘要的同一步数保留独立记录。显式固定与清理预览共用锁和引用索引。
- Chromium 验收 EXP-0009 的真实系列、同条件趋势、best/latest 独立选择、A/B 权重摘要与刷新恢复、评测入口以及逐场景配对统计。真实 128 场景记录的 SI-SDRi 为 4000 步 16.116560、116000 步 26.567084、120000 步 26.540445 dB，同一有效样本口径均为 373 个区域。单场景与 12 场景记录独立分组。大量列表另以 501 个系列、1000 条模拟索引验证，760 像素宽度内每页 20 个系列或 15 条检查点，首屏实测约 238 ms。旧版、聚合后界面及训练计划截图在本地验收目录。
- 隔离 CPU 验收运行新版 CNN（宽度 8，1972 参数）与 SpatialNet（1 层，隐藏及前馈维度 16，136670 参数），各执行 1 个优化步。组合为全区 L1 0.5 与活跃区 Negative SD-SDR 0.1，使用 AdamW 和固定学习率。真实 Small V2 验证场景 `val-000000` 补充并回读了幅度量，FL 的 RMS 比 21.227343、带符号投影 21.216056、输出 SNR −26.119016 dB、SD-SDR 0.414277 dB、固定 PCM 增益下削波比例 0.012260。其余三个区域的尺度指标为不适用。未启动正式 GPU 训练或新 128 场景评测，保留历史权重与归档。

## 2026-12-06 科研工作台界面改版

- 依据 Apple Design Skill 的排版、布局和无障碍指引改版 Web 工作台。正文默认从 14 px 提高到 16 px，表格从 12 px 提高到 14 px，同时调整页面标题、表单、导航和状态标签。数值仍使用等宽数字。
- 总览聚合科研入口和四项真实项目状态。实验组以组名和配置摘要标识，训练、编辑、复制与归档操作按组排列。实验组弹窗使用自适应表单并将预算、检查点保留在可展开区域。顶部状态轮询只更新状态区，键盘焦点和外观控件保留。
- 回归通过 113 项。Chromium 在 390、768、1024、1440 CSS px 核对七个工作台路由，验证浅深色切换、窄窗口展开实验组配置和键盘打开任务中心。窄窗口发现的长标识溢出已修复并复测。对真实 EXP-0010 读取 A/B/C/D 四组与 L1 0.1、0.5、1、5。截图保存在本地 `runs/b16-ui-preview/`。
- 使用 `main.py` 预览于 `127.0.0.1:8023`。本次操作仅进行界面验收，未提交正式科研任务。现用服务进程和工作区已有实验档案改动继续保留。

## 2026-12-06 运行归属、训练起点与检查点图表

- EXP-0010 的四条 0–1000 步记录通过归档 `statistics.json` 中的组 ID 对应 A、B、C、D。实验详情显示真实组名、步数区间、运行日期和 ID 后缀。
- 训练起点拆分为随机初始化、预训练初始化、断点续训三种互斥选择。切换时清空不适用的检查点和训练计划，计划响应区单独展示续训累计步数。组内续训选择仅显示本组兼容记录，单系列可默认定位最新检查点。正式配置仍由后端校验。
- 模型图表支持按检查点身份、摘要、正式评测指标与条件筛选，可点击正式评测数据点打开权重详情。相同权重摘要的文件身份合并显示，训练内验证曲线独立展开。
- Chromium 使用真实 D 组核对 best `fd31c510c365…` 的 12 场景记录和 latest `d8a1d04c4cb7…` 的未评测状态，验证三种起点、1000 + 3000 步计划、指标切换、点击图表选权重、窄屏和折叠交互。113 项 Python 回归通过。未提交训练或评测任务。截图在 `runs/b16-ui-preview/`。

## 2026-12-06 训练运行回收站

- 核对 EXP-0010 D 组运行 `2045ce5f` 从 4000 步续训，收到安全停止信号后在 4198 步自动归档。旧丢弃操作只面向已结束的未归档运行，正式归档引用保护覆盖这次运行的 best 和 latest。
- 模型库和本地运行详情可进入按移入时间排列的运行回收站。确认时填写失效原因，后端在任务锁下持久化标记。标记按实际运行作用于它的所有检查点。常规模型选择、续训、训练曲线和新评测排除失效运行，历史评测、权重、日志和正式归档继续保留。恢复后重新开放选择，记录上次失效原因。
- Chromium 用真实 4198 步运行核验入口、确认对象、取消及回收站导航。状态写入和恢复使用隔离测试。真实运行仍处于已归档状态，未执行移入或永久清除。
- 回归测试通过 114 项，新增隔离验收覆盖失效与恢复、保留权重、排除常规选择和拒绝从失效权重续训。

## 2026-12-07 评测工作台与历史记录

- 检查点评测已包含 Identity、DAS 和 MVDR。仅传统算法的入口保留前 N 个验证场景、原参考和原归档格式。两种任务统一从评测工作台提交。单检查点与同条件批量对照共用划分、范围和指标选择。
- 检查点选择器合并已验证 SHA-256 相同的文件别名，显示合并后的角色。单模型评测保留训练阶段身份，批量对照拒绝重复权重。独立运行、不同场景范围和历史修订保留原身份。
- 历史选择器读取检查点评测、独立评测与训练阶段。改名、归档、回收及恢复由运行目录内的本地元数据管理。回收站支持恢复到移入前的状态。归档和回收站的记录退出默认对照，原评分、日志、权重和实验档案继续保留。
- 记录按数据展示算法、逐区、同条件检查点、MIC 对比、串扰或训练曲线。按 Apple Design 的层级、按需展开和原生表单控件组织页面，省略缺少源数据的旧图表。逐场景数据、修订与原始导出继续可读。
- Python 回归通过 114 项及 11 项子测试。真实 EXP-0010 档案的隔离 Chromium 验收载入 24 项记录，核对两组 12000 步 latest/keep 摘要，并验证图表切换、逐场景分页、两类评测的记录管理、刷新持久化及 390、760、1440 像素窗口。界面截图保存在本地 `runs/evaluation-workbench-verification.png`。正式档案未执行记录变更或新增批量评测。
- 另用实验档案副本分别完成单场景检查点评测与仅传统算法 CPU 评测，验证任务归档、自动选中及图表回读。独立训练控制台浏览器脚本在进入评测前等待续训按钮超时，隔离训练日志留在该脚本的临时运行目录。

## 2026-12-07 EXP-0010 幅度与极性 CPU 诊断

- 九个评测节点逐一验证检查点文件、张量摘要、结构、训练来源、32 个验证场景的分片摘要及预测键。四组 1000 步及 A/D 4000、12000 步的 best/latest 参数和缓冲区逐字节一致。公共 best 116000 与 latest 120000 的权重不同。A/D 的 8000 步 keep 已验身份，D 的 4198 步安全停止阶段和全部旧数据继续保留。
- 复用 288 份原始预测，与 1152 条逐区归档评分交叉核对。32 场景中 FR 19/19、RR 23/23 的同一批样本在九个节点持续逆相，FL/RL 各 0/21。D12000 相对 A12000 的 RMS 比 24.02017 → 12.02620，SI-SDR 22.88 → 22.82 dB。继续训练期间的 SI-SDR 变化与同一步权重对照分别解释。
- 诊断运行 `exp0010-cpu-20261207T052359-0563995`。16 个训练场景拟合固定有符号分区增益，32 个验证场景检查冻结的固定法和 M0 岭回归，然后在额外 128 个验证场景复核。两模型原始逆相均 192/389，固定及自适应后均为 0/389。两方法均降低空区功率，固定法在复核范围的平均空区功率更低。Oracle 单列。仅运行 CPU，未启用测试集或新实验编号。
- 真实波形标量扫点确认普通 L1 在逆相样本零增益处具有纠正梯度。Negative SI-SDR 在零增益导数为零，epsilon 改变邻域梯度量级。实验档案保留冻结参数、配对数据、梯度、负向结果及论文出处。
- 四个指定 Skill 在本机及会话注册范围未找到。首次校验曾把评测对象的规范 JSON 内容摘要当成文件摘要，已统一为项目的内容摘要。默认代理环境的 Web 回归有 5 项本地 HTTP 失败，设置 loopback 直连后 114 项及 11 子测试通过。完整运行证据留在本地 `runs/exp0010-cpu-20261207T052359-0563995/`，公开结果通过统一导出及补充图表清单归档。

## 2026-12-07 EXP-0010 阶段结题

- 普通 L1 权重研究阶段完成。保留历史训练、检查点、诊断及 M0 自适应和 Oracle 数据。EXP-0011 记录为尺度敏感损失与直接波形重建的候选方向，未创建正式训练运行。
- 原诊断的未中心化最小二乘及乘法应用提取为固定分区有符号增益。公共 116000、A12000 和 D12000 各自登记配置，绑定模型文件 SHA-256、推理身份、区域顺序和训练分片。工作台提供单检查点评测选项，另外生成校准身份和神经缓存，保留原始波形与历史评测。引用保护包含校准配置来源。
- A12000 复用首轮 32 份预测，CPU 完成 16 个校准场景和 128 个额外验证场景。额外范围原始 192/389 逆相经固定增益降至 0/389，RMS 比 23.81886 → 0.99166，输出 SNR −27.44 → 21.58 dB，SI-SDR 21.55 dB。场景配对的校准 A 相对校准 D 的 SI-SDR 平均高 0.075 dB，空区功率均值略高。
- 四个指定 Skill 在当前注册列表与本地技能目录均未找到。按 Apple Design Skill 在现有评测表单增加原生复选框和记录标识。增量评测测试覆盖数学、模型和区域兼容、校准引用、独立缓存与历史保留。完整回归通过 115 项及 11 项子测试。补充档案首次导出在统计阶段遇到缺失 CSV 导入，保留本地失败包和日志，修复后复用同一批波形完成归档。

## 2026-12-07 EXP-0011 训练内尺度与评测协议

- 在原实验和四个未锁定组上核对 A/B/C/D，统一引用 EXP-0010 A12000 best（`5329dd81424c…`）。A/B 的 L1 为 0.1/5.0，采用原始输出。C/D 的 L1 为 0.1/5.0，使用该文件已有四区冻结增益计算训练及验证损失。没有创建正式训练运行。
- 校准入口支持训练范围内 CPU 拟合，保存带来源身份及分片摘要的内容寻址配置。部署、原始、严格匹配的固定增益、显式统一冻结增益与 M0 自适应分别解析。以原始预测为共享缓存，记录派生输出身份。Oracle 保留在离线档案。
- 保存 32 场景、额外 128 场景及全量 1000 场景的真实验证协议，范围、分片和指标按现有数据登记。单模型及批量在提交前显示实际场景与复用计划。对照集合记录源实验、评测 ID 和修订，取消只作用于未启动子任务。公开原始评测对象保持原位。
- 初始回归发现隔离测试已复制校准配置目录，以及旧测试试听入口未接收新增关键字参数，修复后保留参数兼容。Chromium 使用现有共享库，分别核对 C 组、公共 A12000 两种输出、实际范围、越界提示，以及隔离对照历史的归档恢复。截图与执行日志保留于 `runs/exp0011-workbench-verification/`。
- 真实 Small V2 隔离 CPU 完成 1 个实验优化步。重载输出等于主体预测乘一次冻结增益。另以 1 个真实场景核对原始、固定和 M0 三份独立评测、原始缓存逐字节保护及 M0 与 EXP-0010 的数值一致性。完整回归包含 GPU 授权及项目单卡互斥测试。没有启动正式 GPU 训练或大范围评测。
- 使用 Apple Design Skill，保留原评测与实验组页面，准备操作放在原有导航内，技术详情按需展开。Planning with Files、Hindsight Coding Agent、Anti Defensive Writing、Shuorenhua 未在实际可用目录找到。

## 2026-12-09 EXP-0011 部署复核与单卡调度

- 本地和远端 main 起点均为 `80a670379705996c7e2ac3aca74ef5a4a332ee0c`。8022 驻留进程 1922089 自 12 月 4 日运行，health 返回 B16.1 和 `7ae9081b973b4e76cd01725d96cf952e1152f729`，校准接口返回 404。同一进程的系统页已经显示磁盘上的新 Git HEAD。8022 为唯一 ZonePick Web 监听，8000、8001、历史验收端口无服务。确认无活动科研任务后在 8022 重启，以 zxw Python 3.10.22 运行。旧进程自有的 TensorBoard 随首次切换重启，最终服务复用 ZonePick TensorBoard 6006。新服务静态资源与磁盘逐字节吻合，响应为 no-store。客户端本地 SSH 转发配置和原浏览器缓存无法在服务端确认。
- 原 EXP-0011 四组无训练记录且均未锁定。保留实验和组 ID，只修改物理 GPU 预设，由 GPU 0 改为 GPU 1。四组真实后端计划均通过，内部逻辑设备 cuda:0，新增从 0 到最多 1000 步。核对 A12000 best 权重完整 SHA-256、张量、内部步数、网络结构、Small V2 数据身份及四区增益全精度。C/D 冻结乘法保留梯度，训练、验证及默认部署沿用原实现。原 32 和额外 128 场景保存方案及跨实验原始、固定增益和 M0 预览均通过。同一原始缓存可导出多种波形，等价输出按评测身份去重。
- 两张 RTX 3090 的 PCI 与 UUID 均与授权一致。GPU 0 由 NVML 报告宿主计算 PID 389219，GPU 1 启动前为 1 MiB、0%、无计算进程。先持项目及 GPU 1 锁，再于隔离目录执行 20 步每次验证 16 场景和 30 步每次验证 128 场景的单/双任务实测，使用真实 Small V2、A12000 best、SpatialNet-small、8 MIC、batch 2、4 秒、4 workers、BF16。每轮覆盖初始、中段和结束验证，各进程独立日志、参数、优化器、随机状态及检查点。首个保护试跑因 NVIDIA 宿主 PID 无法对应容器 PID 而安全停止。后续隔离诊断从空闲卡和项目排他锁开始，监控计算进程数和 3 GiB 最低可用显存。未变更 NVIDIA MPS 或全局计算模式。
- 128 场景复测单/双任务端到端耗时 40.43/80.78 秒，分别完成 30/60 步，总吞吐 0.7420/0.7428 steps/s。训练稳态约 3.49/3.38 总 steps/s。显存峰值 9678/19351 MiB，最低可用 14449/4776 MiB，每进程 PyTorch allocated/reserved 峰值为 8768.64/9328 MiB。GPU 平均利用率 81.94%/91.52%，宿主 CPU 平均 5.31%/7.45%，最低可用系统内存 114.50/112.38 GiB。宿主磁盘读取约 707/16 MB，后测受页缓存及宿主其他活动影响。两轮有效测试均无 OOM。短验证轮的端到端吞吐提升在 128 场景复测中未复现，且无法可靠归属 NVML PID，本机双任务保持禁用。
- 工作台加入持久化 GPU 队列和配置开关。默认每次占用一张物理卡并运行一个任务。可暂停、恢复和取消排队，可安全停止运行中的任务并用已保存检查点续训。已有队列在服务启动时保持待命，由显式操作继续调度。双任务预约需要本地通过验收的工作负载显存估计及进程身份核实。跨卡、外部负载、容量不足和预约并发均受保护。子进程继承资源锁，服务退出不释放仍在训练的预约。
- 全量 Python 回归 119 项及 11 项子测试通过。真实 Chromium 核对 C/D 的有效训练配置、三种初始化、32 场景预览、保存方案、历史记录及场景输出选择。隔离 Chromium 经真实 HTTP 完成排队、等待原因、暂停、恢复与取消，未启动 worker。证据保存在本地 `runs/exp0011-deployment-20261209/`。未提交正式训练或评测。Planning with Files、Hindsight Coding Agent、Anti Defensive Writing、Shuorenhua 在可用技能目录及注册列表中缺失。使用 NVIDIA Skill Finder、Cloud Desktop 和 Apple Design，浏览器复用本地 Chromium 及字体。

## 2026-12-09 统一工作台默认启动端口

- 起点本地和远端 main 为 `39f04eb4fa2801017e2457e527ec33ae2fc7776d`。查明默认配置仍指定 8000，备用 8001，此前部署由命令行指定 8022。现场 8022 的 ZonePick 为 PID 2303592，8000、8001 无监听，因此没有重复进程需要停止。检查 Web 任务、完整训练列表和等待队列，未发现活动或等待任务。TensorBoard 6006 由 PID 2254900 持有。`configs/local/app.json` 不存在，VS Code 工作区无端口覆盖。
- 默认入口统一为 `127.0.0.1:8022`。`main.py` 与 `python -m zonepick serve` 共用绑定及复用判定。项目身份、工作台版本和 Git 提交必须匹配才复用。旧版或其他占用直接报告冲突，入口不再尝试备用端口。保留显式端口和地方配置覆盖，以及原 TensorBoard 6006 复用机制。启动日志和 health 提供驻留服务提交、PID、工作目录、实际端口及配置来源。
- 使用真实 HTTP 在临时台验证同版本标识但不同提交的拒绝、显式调试端口、隔离配置来源和精确同版本复用。正式环境验证无参数启动、重复执行、从外部路径运行脚本及 CLI 入口。重启前复查活动任务，保留既有 TensorBoard 和用户本地 `main.py` 空白改动。验收证据写入 Git 忽略的 `runs/default-port-20261209/`。未启动正式训练或评测。

- 按用户要求将 Web 控制权交回其终端。确认 8022 驻留进程为本轮无终端部署的 PID 2327505，训练、评测和队列均为空后停止该 Web 进程。8022 已释放，TensorBoard 6006 继续运行。用户直接运行 `python main.py` 可在前台持有工作台并用 Ctrl+C 关闭。

- 用户要求 Web 和 TensorBoard 同启同停。核对 6006 的 ZonePick 登记、PID 启动身份、仓库目录和日志路径后，停止此前部署遗留的 TensorBoard PID 2254900。确认 8022 和 6006 均已释放。下次无参数启动由同一个前台入口持有两个服务，Ctrl+C 关闭本次启动的进程。

## 2026-12-09 B17 科研工作台与历史档案

- 起点为 `06c6fa0`。用户要求保护进行中的 CPU 评测。先读取任务与现有归档，核实对照任务已完成。用户关闭其服务后，通过独立端口进行只读验收。未提交新训练、正式评测或尺度拟合。正式数据、权重、预测缓存及冻结协议原位保留。
- Apple Design 使用 `/root/.codex/skills/apple-design/SKILL.md` 及布局、组件、可访问性参考。oil-ui 使用 `/root/.agents/skills/oil-ui/SKILL.md` 及轻路径和独立评审。桌面工作以当前研究对象、主要操作和短页头为焦点，数据为主要视觉内容。蓝色表示选中，测试键盘焦点、窄窗和长字段。初轮独立视觉审查发现实验详情加载错误、缺中文字体和模型摘要过密。独立任务走查发现初次加载时按钮过早启用、候选与最终方案计数及输出策略作用范围不清。修复后重拍。Planning with Files、Hindsight Coding Agent、Anti Defensive Writing 和 Shuorenhua 未在当前技能目录与注册清单找到。
- 正式实验详情拆分为概览、实验组、训练、评测、结论和文件。评测历史移除训练内验证，协议、组、步数及输出分别筛选。新建评测提供五步及紧凑模式。完整机制对照替换原草稿，报告候选合并，使用后端预览核验及摘要保护。模型库按训练系列管理检查点，在正式评测表中标明输出策略。尺度恢复展示实际来源及四区系数，拟合前可核验训练范围。
- 核对 EXP-0001 至 EXP-0011 的显示号和存储身份，校验可读的增量评测修订及逐算法对象。模型库 51 条检查点记录均有本地文件并通过摘要检查。EXP-0011 A 组的 400 步验证最优和 1000 步最终状态可区分。发布 32 场景对照清单，包含 8 个 EXP-0011 输出及 2 个 EXP-0010 公共基线输出。修复析因统计覆盖一般逐场景配对样本的问题。结果及修订见 [首轮对照清单](../experiments/neural/R-4ba6f8e2348e40c9baa5822345f8dd6f_research/comparisons/EXP0011-CMP01-step001000-mechanism-val000000-n0032.json)，展示号及存储路径见 [科研目录](../experiments/catalog.json) 与 [实验索引](../experiments/INDEX.csv)。
- 计时使用 `algorithm-wall-v2`，同场景分开保存推理、后处理、缓存 I/O 和指标计算。原始缓存派生的历史校准时长保留，只在完整 RTF 读取视图标记为待核实。EXP-0011 A 组原始完整 CPU RTF 为 2.6657。校准旧值约 0.0002657，无法作为完整实测比较。真实 FR、RR 投影系数从 −22.95566、−28.09915 变为 0.98605、0.99678，正 SI-SDRi 与有符号投影并列保留。
- 浏览器及命令证据放在本地 `runs/b17-acceptance/`。Chromium 实际打开主要页面、三份校准配置、训练集拟合预览、四区结果和 10 项真实对照，核验 760px 窄窗口及修改范围后旧预览失效。历史版本访问旧对照详情复现 HTTP 400。此次保留历史路径和原始名称，界面提供可追溯下载别名。

- 用户提交 `7495079` 后，8022 仍由本次 B17 部署的 `9cc6f3e` 进程占用，入口按提交一致性拒绝复用。核对训练、评测和队列均空闲后，停止本次持有的 Web 和 TensorBoard。以当前提交实测 `main.py` 无参数启动、health 提交一致、TensorBoard 可访问及退出后双端口释放。服务控制权交回用户终端。

## 2026-12-11 B18 完整模型、机制方案与工作台

- 起点为本地及远端 main 的 `6bf4db4`，工作区干净。核对实验和评测目录、持久化协议、任务和 GPU 队列。项目没有活动训练或评测，队列待命且并发为一。宿主 GPU 有其他工作负载。验收使用回环端口和隔离工作台状态目录。
- 将完整模型与独立推理方案接入同一解析链。常规评测直接使用检查点内置处理或已登记方案。方案基于实际检查点内容登记并校验内容摘要。提交与 worker 核验计划摘要，执行再次核对评测 ID。固定 1000 步条件按检查点元数据验证。历史方案复制逐项核对原评测身份。
- 验证 EXP-0001 至 EXP-0011 的 36 个正式运行和 51 条权重引用。EXP-0011 四个 1000 步最终检查点各有独立摘要。真实配置 L1 为 0.1、5.0、0.1、5.0。A、B 无内置校准。C、D 内置配置与公共冻结配置一致。首轮十项 32 场景均复用原评测 ID，五项析因对照各有 32 场景、84 条共同有效区域记录。额外 `val-000032` 至 `val-000159` 有保存协议，EXP-0011 正式档案中无对应结果。该范围在 EXP-0010 使用过。此次保留原档案并预览了追加评测。
- 新增科研评测导航及常规和机制流程，复用实验页组件。模型库展示组成、实际训练步数与独立方案，并以完整模型自身结果作为默认性能。四区布局和名称在评测、标定、模型和试听共享。试听可切换已登记方案，统一播放音量与算法增益分开处理。旧场景缓存的已核验数值实现复用原缓存键。真实 4096 采样点片段检验 C 组一次增益，工作台处理与训练内 float32 乘法的最大绝对差约 4.96×10⁻⁸。
- 使用 Apple Design、Oil UI、Liquid Glass Design、Anti Defensive Writing 和 Shuorenhua。Planning with Files 与 Hindsight Coding Agent 在当前注册及安装目录中缺失。独立静态视觉审查首轮 7/10，修复评测预览遮挡、裁列、方案命名和列表密度。验收截图及运行记录位于本地 `runs/b18-acceptance/`，技术与操作说明见 [工作台架构](ARCHITECTURE.md#完整模型与独立推理方案) 和 [操作指南](B18-GUIDE.md)。
- 125 项自动化测试通过。真实浏览器核对主要页面、明暗主题、四种尺寸的评测预览、历史方案恢复和模型库到试听跳转。实测无参数 `main.py` 在 8022 启动 B18，重复执行复用本服务，退出释放 8022，原 6006 TensorBoard 由原持有者继续管理。本轮未启动正式训练或评测，改动保存在本地工作区。
- 最终 Chromium 使用已配置的六个资源路径复拍前后主要页面。隔离目录运行两项单场景 CPU 试听，验证已登记方案输出、统一播放音量和 A/B 切换。模型卡至试听的焦点与 125% CSS 缩放通过。两项试听均完成，本轮临时浏览器服务已退出。

- B18 选择器复核。实验评测合并快照与模型库元数据时，部分历史快照的空组名覆盖了模型库组名。改为按实验组 ID 使用登记名称，模型库合并按实验、训练阶段和检查点匹配。评测、训练和试听使用组名优先的系列标签，保留实际步数和内置增益状态，日期缩短为日。隔离 Chromium 核对评测单选与批量、训练系列、预训练、续训、实验组编辑，以及试听主对象与 A/B 对照。确认 EXP-0011 A 组 1000 步最新状态和 400 步验证最优均能单独选择。

## 2026-12-11 正式评测指标显示复核

- EXP-0011 的 128 场景对照（`val-000032` 至 `val-000159`）已归档八个方案，同一神经算法的八份修订各有 11 项可选指标。B18 的默认对照表只取 6 项，转置、区域和机制视图也受同一截断影响。五种视图现使用同一指标定义，恢复幅度、极性和质量指标，并展示归档已有的多参考 SIR、目标联合投影系数及计时分项。配对表补齐已返回的分位数与排除区数。
- 八个方案中，四个完整模型保留 128 场景完整 RTF 实测，两项附加增益从原始预测缓存派生且有 128 场景后处理 RTF，两项消融复用输出且没有完整计时。界面区分这两类缓存计时，并保留首轮 32 场景历史计时的待核实状态。推理、后处理、缓存 I/O 和指标计算各自展示，分项按场景汇总。评分、评测身份、修订和归档原值均未变更。
- 正式历史和逐场景表补齐基础指标与四区串扰分项，模型库补齐已归档的正式指标，旧 CSV 结果按实际列显示且分页保持同一列结构。按 Apple Design 复核：主要任务和数据优先，计时来源可追溯，视图与标签一致，保留用户切换视图的控制，窄窗横向表格可获键盘焦点，原有折叠层级保留，字段精度与缺失状态经核对，装饰性动效与本次任务无关。
- 125 项 Python 测试及 11 项子测试通过，评测图表 Node 测试通过。隔离 Chromium 核对真实 128 场景集合的五种视图、八个投影误差、正式历史和逐场景表，以及 760px 宽度下的键盘横向滚动。模型库 A/C 分别验证两种缓存计时状态；五种麦克风布局历史档案验证感知指标图表、逐场景指标及跨页表头一致。本轮未启动训练或评测。

- 按用户意见移除「分析与结论」中重复嵌入的「正式归档说明」。该页显示实验自身可编辑的分析、结论、后续方向和备注。README 作为历史档案保留，正式指标继续由评测记录和对照集合提供。

- 清理重复的 B17 档案核对、B18 工作台验收及四份本地过程报告和审计草稿。正式结果及映射继续引用科研目录、实验索引和对照清单，推理方案定义归入架构文档。常规验收只在本文件简记。

- 尺度恢复拟合复用模型库两级选择器。先选实验组及训练系列，再按实际步数降序选来源检查点，保留独立文件身份与角色。隔离 Chromium 核对 EXP-0009 数字排序、EXP-0011 A 组 400 步训练验证最优与 1000 步最新状态、真实校准预览及切换系列后预览失效，760px 窄窗通过。未启动拟合。

- 共享检查点选择器按科研目录的中文实验名分组，沿用已登记的实验组名和实际系列号；模型库、尺度恢复、训练、评测和试听共用这些名称。EXP-0008 是 Pilot V2 可行性训练，EXP-0009 是 Small V2 基线训练。EXP-0010 12 月 7 日评测引用与 A 组 12000 步 best 的文件身份、所属实验和 SHA-256 一致，模型库显示其训练来源一次，历史评测仍可查。隔离 Chromium 核对上述页面、历史评测归类和试听选择的原始检查点 ID。

- EXP-0011 B 组本地配置 `8a5318a5…` 绑定 1000 步最新状态 `43c87be7bba7…`，拟合范围为 `train-000000` 至 `train-000015`。同一步验证最优使用不同权重。评测和训练共用来源命名、范围、摘要和四区增益，按实际权重筛选匹配配置。科研机制研究支持在单检查点评测中登记并选用，模型库增益卡可直接打开对应评测或训练配置。档案及对照详情可追溯实际增益来源。
- 实验列表、模型库、训练系列和共享选择器统一按实验编号、实验组、系列排序，检查点按实际步数降序。训练运行和任务补充中文实验名称。隔离 Chromium 在 760px 核验八个导航页面、任务中心、真实 B 组两个检查点、登记后的单一 B 组预览、训练匹配和两条直达入口。测试只使用临时工作台状态，未启动拟合、训练或正式评测。

## 2026-12-12 EXP-0011 逐场景复核与结项

- 核对四组 1000 步训练、三批评测的 24 个任务条目、B 组固定增益拟合及全部 22 份独立评测修订。依据 7,424 行场景×区域指标复算分区统计、析因差值和 B 组配对分布，验证 9 个检查点文件和 9 个分片的摘要。三项任务复用原修订，追加集 `val-000082 / FR` 的 PESQ-WB 失败保留。样本是既有 Small V2 模拟验证范围，本轮未重跑正式评测或训练。
- 发布追加集十项机制对照、B 组四方案对照及其匹配固定增益公开配置。两份新增评测沿用原评测 ID、修订、处理定义和计时来源。科研目录同步为完成。B 组匹配固定增益在 128 个追加场景全部提高输出 SNR，M0 自适应存在空区残余功率的尾部风险。结论、统计和结构化日志核验见[正式档案](../experiments/neural/R-4ba6f8e2348e40c9baa5822345f8dd6f_research/README.md)。
- 在空运行目录读取三份对照并恢复两份新增对照，核对恢复后的评测身份。公开配置与原本地拟合副本按内容摘要只显示一次，保留来源文件。
- Python 全量回归首轮通过 120 项，本机 HTTP 代理影响的五项 Web 测试在设置回环地址直连后通过，同组复跑共通过 6 项。Node 评测图表测试通过 2 项。

## 2026-12-13 原生六麦 SpatialNet-small 前置开发

- 起点为干净的 `main`，HEAD 为 `e720798`。复核 EXP-0011 正式档案、训练配置和数据协议。读取 Apple Design、Anti Defensive Writing 与 Shuorenhua。当前会话和本机技能目录均未找到 Planning with Files 或 Hindsight Coding Agent。规划追加至 PRD，开发经验和验收结果记录在此。
- SpatialNet-small 原生接收 8 或 6 麦，参数量分别为 1,589,688 和 1,587,768。六麦从现有母阵列选择 M0、M1、M2、M3、M4、M7，输入编码器接收 12 个实值特征。四路复数输出按 FL、FR、RL、RR 排列。先初始化主干和输出层，再初始化编码器，同一种子下两组共享层逐元素相同。编码器使用各自的输入维度和扇入，新建八麦模型的初始权重随初始化顺序变化。保持原参数注册顺序以兼容八麦优化器状态。实际 A12000 best 核对 SHA-256 后，新旧八麦前向输出逐元素一致。冻结的八麦评测及增益身份继续有效。
- 复核 `small_v2` 冻结清单摘要、两轮 62 次训练切片的通道与裁剪、8 个验证切片的通道及四区参考、128 个分层验证索引。CPU 单场景重复 25 次更新，损失从 11.802 降到 −19.795，梯度有限且编码器参数更新。两组各跑 2 步，六麦检查点恢复至第 4 步。八麦检查点恢复至六麦时被拒绝。
- 在隔离工作台用真实 `small_v2` 数据独立拟合两份检查点增益，拟合范围均为 `train-000000` 至 `train-000001`。验证范围为 `val-000000` 至 `val-000001`，每组记录 8 行场景与座区数据。保存的八麦范围支持六麦先选，保留相同场景、分片摘要和物理 M0。跨麦数提交同时核对初始化、训练条件、步数及输出策略。配对 SI-SDR、SI-SDRi、SNR 各覆盖两个场景。空区结果提供功率均值、P90、最大值和场景编号。显式 CPU 推理得到四路 16 kHz、6 秒 PCM WAV，统一试听增益。
- Python 127 项及 Node 2 项通过。Chromium 核验六麦训练预览中的参数量、通道和 M0，并在 1440 与 760 像素视口核验评测详情、跨麦数分区表及配对差值。旧浏览器全流程回归在开发档案进入科研评测时收到「所属实验不可用」，本轮通过独立评测验收覆盖新流程。两张 RTX 3090 多次查询均占用 18,974 MiB，观察到活跃计算。按负责人确认，本轮跳过单卡 GPU 冒烟测试。工程证据位于 Git 忽略的 `runs/exp0011-workbench-verification/native-mic-20261213/`。项目正式实验目录未变更。

## 2026-12-13 项目入口与文档同步

- README 更新为当前功能、八页工作台及本地启动入口，补充原生 8／6 MIC 能力和配对评测。同步训练环境、输入维度、工作台指南与评测协议。旧单区示例仍可运行，早期 WSL2 两秒样本的 SI-SDR 记录移至此处。自由场 5 通道由 −0.38 升至 0.30 dB，dEchorate 5 通道由 −1.31 升至 −1.15 dB，McVAMPIRE 14 通道由 10.23 降至 −3.12 dB。
- 常规验收统一引用本文件，环境文档保留可复用的回归命令。仓库未发现独立的工程验收过程文档。保留历史开发实验和正式科研档案，包含阶段审阅及性能证据。AGENTS.md 增加提交或推送前对 README、约束、相关说明和待提交文件的同步检查。

## 2026-12-13 存储管理与缓存清理

- 存储表、候选文件和清理结果按 1024 换算 B／K／M／G／T。运行明细默认折叠。预览标明到期和超容量原因，修改条件后撤销旧确认。提交摘要代替整份清单，执行时核验条件、候选身份及单链接状态。试听与评测持锁时拒绝删除，操作结束后重新读取占用。
- Python 全量 128 项通过。隔离 Chromium 验证空预览、修改条件、文件变化后拒绝清理、确认及刷新。真实缓存只读预览共 2,098 项，默认 7 天和 5 G 条件下候选为零。

## 2026-12-13 工作台 2.0 · Phase 0 记录工作台审计与恢复计划

主入口与八路由通过浏览器基线检查。保留原修改，复用本地 Chromium 与 CJK 字体。设计取舍见 findings.md。

## 2026-12-13 工作台 2.0 · Phase 1 统一工作台外观、玻璃导航和命令搜索

浏览器通过外观持久化、键盘导航与断网重试。桌面、窄屏基线和复查截图保留在本地。

## 2026-12-13 工作台 2.0 · Phase 2 在 EXP 内管理研究标签、分组模板与原生阵列差异

EXP-0012 两组实存配置仅麦数不同。浏览器核验旧评测入口及 760、390 宽暗色页面。

## 2026-12-13 工作台 2.0 · Phase 3 增加核心指标方案与可追溯评测明细

核对 EXP-0011 评测原始 JSON、座区筛选和全局排序。缓存计时独立标注，增益目标为 1。

## 2026-12-13 工作台 2.0 · Phase 6 增加科研统计、失败案例与论文图表

跨实验分析从独立评测修订读取真实数据，核对参考协议及共同场景分片。场景等权统计采用 2,000 次场景 Bootstrap、精确符号检验和 Holm 校正。隔离 Chromium 读取 EXP-0011 四份 128 场景修订，FL 联合筛选得到 512 行，核验四区串扰、波形、时频谱、五种下载、收藏与下钻。定向 Python 24 项通过，390／760／1440 像素布局通过。证据保存在本地 runs/wb2-1213/phase6/，未运行正式训练或评测。

## 2026-12-13 工作台 2.0 · Phase 5 增加四区试听、配对播放与信号分析

- Apple Design 用于车厢俯视图、试听卡片和键盘操作。二维坐标、区域边界与发声区间按真实场景读取。修复区域标签与麦克风编号叠压。浮点 WAV 保留原始采样，播放控制采用同一音频时钟。新增单场景多参考投影视图，残差和叠加沿用实际参考定义。对 27 个数值源码、预测生成段、方案解析和路径计算做逐字核对，精确匹配时沿用既有缓存键。
- Python 137 项和 Node 6 项通过。Chromium 验证真实 2/3/4/6/8 MIC、测距、独立及多轨播放、循环、增益、8/6 MIC 配对、分析、八页四种视口，以及旧档案分页和下载。CPU 试听产物进入隔离运行目录。全流程训练浏览器在原续训选择器停止，单独复用其隔离 CNN 权重验证训练页到试听及浮点输出。证据见本地 `runs/wb2-1213/phase5/`。

## 2026-12-13 工作台 2.0 · Phase 4 串联训练预检查、全局任务与科研资源

EXP-0012 两组预览均为 1,000 步，核对同一 small_v2 划分摘要和物理 M0。八麦 1,589,688 参数，六麦 1,587,768 参数。所选 GPU 0 正忙，未提交正式任务。任务中心的紧凑完整历史实测为 88 条运行、35 项后台操作与约 75 KB。检查点和结果继续使用原身份。

定向 Python 13 项通过。Chromium 核对真实 EXP-0012 总览、任务历史与日志、原生六麦预检、模型参数和数据集分布，以及 390 像素暗色页面。隔离 CPU 流程通过重启、续训、归档、显式评测与缓存管理，在仅含待提交内容的快照中复跑通过。资料位于本地 runs/wb2-1213/phase4/。EXP 提供手动阶段入口。

## 2026-12-14 工作台 2.0 · Phase 7 增加全屏成果演示与隔离场景实验室

- Apple Design 用于全屏层级、键盘与控件尺寸。演示从正式场景及既有试听缓存读取数据，保存顺序、模型组合和指标。桌面 1440 像素全屏可见四区，390 像素暗色与 760 像素布局通过。阶段浏览器覆盖方案恢复、页面快速跳转、原始混合音频电平及只读演示。
- 场景实验室复用正式配置的阵列几何、已有 RIR 与模型加载器。两段 0.8 秒真实索引语音场景实测鞋盒仿真、物理 M0 10 dB SNR、8 MIC Identity 和 2 MIC DAS。二麦基线从 M9 按公开代表点对齐至物理 M0。另用 Pilot V2 SpatialNet-small 100 步检查点和现有环境噪声录音验证 CPU 四区输出。模板复验素材和权重摘要，探索产物与关联保留在独立运行目录。Python 全量 140 项通过。浏览器证据位于本地 runs/wb2-1213/phase7/，隔离运行目录自动清理。

## 2026-12-14 工作台 2.0 · Phase 4 补齐可控科研流程

- 科研流程保存正式实验组配置及划分、可选检查点角色、评测范围和确认项。显式启动后复用原训练和 GPU 队列。训练阶段先正式归档，再按权重摘要核验检查点与评测。各步骤可暂停并从既有子任务恢复。报告继续使用实际评测修订与统计服务，遵循公开归档约束。正式归档页在空运行目录也可定位报告。
- 定向 Python 7 项通过。隔离 CPU 验证子训练已启动而流程尚未写回 ID 时，恢复只接回原运行。暂移并恢复隔离权重验证核验失败与重试。Chromium 核对人工评测预览、授权自动分析和报告、暂停与服务重启、任务日志，以及旧训练全流程。EXP-0012 只读核对六麦 1000 步及学习率 0.0001、先显示加载状态、当前组历史范围，以及桌面和窄屏页头。证据在本地 runs/wb2-1213/workflows/。未启动真实项目训练或评测。
- 另在独立 CPU 工作区按自动确认设置运行八麦与六麦 SpatialNet-small，各执行 1 个优化步，得到两个独立评测修订 1 和 1 个共同配对场景。待提交快照复跑定向 Python、流程 Chromium 和旧训练 Chromium，全部通过。

## 2026-12-14 工作台 2.0 · Phase 8 完成兼容性复核与工作台恢复

- 演示的场景切换在 390 像素保持同排。外观滑块拖动时应用主题变量，结束后保存，折叠侧栏时也能在外观面板预览宽度。移除失效的概览样式并同步测试入口。
- 训练监控读取紧凑列表和单条选中运行。顶栏和训练轮询等待当前请求，遇到超时可恢复。真实训练列表由 850,769 B 降至 17,765 B，系统资源摘要为 907 B。工作台启动和训练状态查询不枚举检查点。
- 发现恢复前 8022 无监听。GPU 1 的六麦与八麦运行均完成 1,000 步并已归档。四份检查点的 SHA-256 与记录一致。既有 TensorBoard 继续运行，原服务退出原因未能从存留记录确定。
- 隔离 CPU 全量 Python 141 项通过。最后的启动、工作台、接口及训练修正通过 15、29 和 3 项定向 Python 回归及 6 项 Node 回归。Chromium 通过外观拖动、保存、重置，窄屏演示和悬挂请求恢复。EXP-0011 的 512 行逐区记录中五项指标逐一与归档一致，FL 筛选为 128 行。真实 8／6 MIC 采用各自通道顺序和物理 M0。证据保存在本地 `runs/wb2-1213/phase8/`。
- Chromium 在 1440 浅色、1920 暗色和 390 暗色各检查 11 个路由，通过宽度、页头与阵列布局检查。用已有真实归档复查两条 GPU 1 运行、1000 步和逐步记录，以浏览器拦截模拟 999→1000 步、HTTP 503 与请求挂起，验证状态恢复。

## 2026-12-14 工作台 8022 服务更新

- 运行中的 B18 仍为 `955100c`，工作树已到 `e447f9a`，启动器按完整提交拒绝复用。核对任务中心 90 条运行均已归档、35 项后台操作均已完成，训练队列未启用。仅重启 Web 并保留既有 TensorBoard。
- 原启动命令成功复用 `e447f9a`。工作台首页、训练页和原 TensorBoard 均返回 HTTP 200。日志保存在本地 `runs/wb2-1213/phase8/web-restart-e447f9a.svQS60.log`。

## 2026-12-16 训练读数、评测筛查与实验归档复现

- 修复干净仓库将原生六麦基线误列为 EXP-0023 的问题。公开目录补齐 EXP-0012 中文名称、研究问题和证据边界；保护本地编辑、回收及保留编号。归档页按真实麦数和阶段区分运行，展开可核对实际配置、曲线、训练内验证与检查点；正式评测单独核对所属实验、阶段、检查点 ID 与权重 SHA-256。首轮八麦与六麦各 1,000 步不是正式配对评测，后续进度不从旧预案推定。
- 参照 Apple Design 和 Oil UI 打磨训练与评测阅读路径：区分累计步数、预计轮次与估算口径；极小空区功率使用科学计数，真实零和缺失值单独显示；完整算法 RTF 与缓存派生计时分开。训练历史深链按实验及运行定位，不将旧记录或其他曲线错列为当前运行。
- 干净检出共核对 20 个档案、55 次运行、230 个公开下载入口和 44 条最新正式评测记录。现存归档原值、公开训练配置与算法文件逐字节不变，未接入真实服务器或运行正式训练/评测。云端 Chromium 核验桌面及窄屏真实档案、评测和训练深链，并用测试夹具核对极小功率、断线恢复和窄屏读数。Python 全量 140 通过、5 跳过；3 项多进程评测测试受云端进程通信限制，基线在同环境有相同失败。手机真机及实验服务器运行不在本轮测试范围。

## 2026-12-21 新版科研工作台发布验收

- 从远端 main `5fa4703` 和开发分支 `1f1b522` 开始，使用独立 worktree、`zxw` 环境和原有 Chromium。保护工作区两份正式评测及八个指标对象，逐文件核对公开字段、对象摘要及实际验证分片后原样纳入 EXP-0012。项目原有 92 条运行均已归档，队列无待执行项，共享 GPU 有其他负载。
- 续训预算统一计入已完成 Epoch 和当轮消费进度，已到上限时拒绝启动。零步安全停止记录为取消。修复实验组读数异步刷新使配置对话框无法打开的问题。原推理数值文件和公开几何、模型结构、损失、数据划分、参考和评测协议保持原样。训练预算变更通过已核验源码摘要继续读取历史试听缓存。
- 六麦、八麦各自 best 与 latest 实际均为 1,000 步，已核对四份摘要。两份 latest 均保存优化器、调度器、随机状态和当轮 2,000 个已消费样本。浏览器预检显示各需新增 119,000 步至累计 120,000 步，间隔 4,000 步验证并长期保留。正式评测各含 12 个共同场景、4 种算法和 4 座区，共 384 行。统计页可配对 12 场景，旧记录的初始化元数据不足，通用配对视图标为探索性。
- 在科研 Web 界面应用 Apple Design。目的对应归档及阶段定位，用户控制对应主动预览和重试，责任对应检查点和评测来源，熟悉性对应原生控件，灵活性经过窄窗和键盘走查，简洁性对应默认折叠，工艺覆盖低功率及状态切换，反馈使用就地状态。文档使用 Anti Defensive Writing 和 Shuorenhua，Planning with Files 与 Hindsight Coding Agent 未找到，沿用现有计划与经验记录。
- Python 149 项、Node 7 项通过。Chromium 逐项覆盖归档、读数、指标、实验组、任务与预检、导航、配对分析、四区试听、隔离安全停止与续训、科研流程及场景实验室。独立端口检查了运行提交、同版本复用、刷新、静态资源不缓存和关闭时释放端口。验收日志存入本地 `runs/workbench-release-20261221/`。正式作业由负责人启动。

## 2026-12-31 EXP-0012 配对评测修复

- 用真实 120000 步 `latest` 复现正式预检。预检 HTTP 200 返回不可提交，提交 HTTP 400。唯一拦截项为续训前验证开关不同。八麦开启，六麦关闭。该验证以独立加载器执行并调用 `validate(save=False)`。修复后保留监控字段，并继续核对初始化、步数、检查点选择、验证范围、场景分片、参考、区域和输出策略。
- 以同实验和相同阶段末权重摘要读取旧归档的本地组关联。四份 best/latest 摘要与真实张量结构核验通过，均为累计 30 Epoch、120000 步。现有训练、权重、评测定义和历史产物保留。
- 隔离 CPU 工作台在 `val-000000` 至 `val-000011` 为八麦和六麦各归档修订 1。两组各有 48 条模型区级记录，12 个场景完全配对。检查原有 158 份历史评测文件内容。1000 场景、50 个分片的未校准正式草案通过预检，正式任务待确认。详细请求、指标及运行日志保存在本地 `runs/exp0012-evaluation-repair/`。
- Python 160 项、Node 7 项通过。Playwright 核验工作台导航、指标、EXP-0012 实验组、配对预检、逐场景结果及刷新后回读。Hindsight 当前无记忆服务可用。复用经验是在续训比较中保留训练内监控的原始字段，并以训练过程和评测条件判断配对资格。
