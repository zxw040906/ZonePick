# smoke_v2 场景质量

复核发布的真实分片与生成质量报告。说话人数、语种、材料、重叠和吸声分布取自生成并按场景记录，坐标图只抽取前三个分片内的每四个场景。每套版本共用 V2 开发资源和场景序列。数值用于开发质量检查。

复现：使用 configs/benchmark/smoke_v2.json 生成后，执行 PYTHONPATH=src python scripts/verify_development_v2.py quality data/scenes/smoke_v2。
