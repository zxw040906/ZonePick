# Pilot 五档 MIC 传统算法对照

在 pilot_v1 开发测试集的全部 100 个配对事件上，比较 Identity、固定几何 DAS 和观测协方差几何 MVDR。每个事件输出固定 FL、FR、RL、RR，覆盖 8、6、4、3、2 MIC。共有 6000 个评分行，推理失败 0 行。物理 M0 混响作为所有布局的目标，2 MIC 的传统输出仅用公开代表点做 M9 到 M0 的传播时差对齐。SI-SDRi 使用相同布局的 Identity。

三种算法的逐档指标见 summary.csv，且按区域和场景保留明细。DAS 的平均 SI-SDRi 在 −3.91 到 −2.21 dB 之间，MVDR 在 −7.50 到 −1.41 dB 之间。这组负向结果表明当前定向和后端输出与 M0 完整混响目标存在明显偏差。少麦布局在某些配置下获得较好的均值，仍需把有效空间差异、位置补偿和目标混响失配分别检验。Pilot 的固定场景位置和暂定鞋盒条件限制了结论范围。

对照配置为 512 点 STFT，MVDR 使用全帧观测协方差及 0.01 对角加载。模型未参与本实验。RTF 以同机 8 worker 的并发条件计时。SNR 曲线汇总各有噪声条件内的有效评分行，四区串扰以去直流 M0 参考联合最小二乘系数平方表示。

复现命令为 `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m zonepick evaluate data/scenes/pilot_v1 --workers 8`。

感知指标分支另用 8 MIC 的两个 Pilot 测试事件做运行验证，相应 STOI 与宽带 PESQ 在独立复跑目录。主表覆盖 100 个事件，报告 SI-SDR 系列、联合投影与耗时。
