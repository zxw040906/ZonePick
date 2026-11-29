# Small V2 开发数据质量

完成并校验 8,000/1,000/1,000 场景。Smoke、Pilot 与 Small 使用相同开发池，事件序列按划分嵌套。该版本只存主 M0 参考与活动标签。因共享存储等待，保留首批 8 worker 写入的分片，再以 4 worker 续生成。独立全量回读复用全部 500 分片。图表使用真实质量记录和固定位置抽样。

重跑使用 configs/benchmark/small_v2.json；复核与坐标抽样执行 PYTHONPATH=src python scripts/verify_development_v2.py quality data/scenes/small_v2。运行同时屏蔽 CUDA 并限制 BLAS/OMP 为单线程。
