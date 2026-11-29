# V2 声学与传统算法受控诊断

对 8 MIC 的单人、双人、四人自由场，四人混响、四人混响加噪、区域边界共六组受控条件评分。使用固定种子的独立宽带随机信号。公开代表点参与普通 DAS/MVDR。另给脱除已知噪声的 Oracle-DAS 诊断，不混入性能表。自由场标准两麦布局下，镜像响应逐值相同，轻微麦克风扰动可打破数学对称。不能据此推断实际左右分离能力。

复现：PYTHONPATH=src python scripts/verify_development_v2.py acoustics data/scenes/pilot_v2。
