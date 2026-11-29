# pilot_v1-evaluation 传统基线

验证集前 12 个事件，运行 Identity、DAS 和观测协方差几何 MVDR。比较 V1 与 V2 时，编号仅指两个版本各自的场景顺序，事件内容和活跃区数不同，属于描述性对照。V2 2 MIC 的公共 M0 与原生 M9 在相同事件上比较，但任务参考不同，结果按不同协议归档。

复现命令为 zonepick evaluate 对应数据版本，参数使用 --split val --limit 12；布局与参考按 config.json。
