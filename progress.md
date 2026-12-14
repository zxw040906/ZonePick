# 执行进度

起点 7f8797e，main。原有修改包括 AUDIT、B18-GUIDE、console.js、evaluations.py、results.py、test_training_console.py 和 training_console_browser.cjs。本地 runs/wb2-1213 留存原差异和截图。当前提交以 git log -1 为准，逐次文件见 git show --stat。

Phase 0 已启动主入口，核查八路由、19 份档案、5 个生成版本。未检测到项目训练，两卡各占用 18974 MiB。基线 Chromium 首轮缺中文字形，已用现存 CJK 字体重拍。下一步执行 1、2，后续见 task_plan.md。

Phase 1 从 7514947 开始。app.html、app.js、shell.js、app.css、models.js、server.py 与 tests/workbench_shell.cjs 完成导航、搜索、外观和状态反馈。Chromium 通过系统主题、保存恢复、快捷键、断网及错误重试。开发服务曾因提前登记未落盘静态文件启动失败，已恢复。后续按阶段同步白名单和文件。

Phase 2 从 5866aa8 开始。pages、groups、research、exp.css 完成 EXP 标签与组管理。experiment_workbench_browser.cjs 在真实 EXP-0012 验证键盘、卡片、表格、复制和配置差异，拦截写入。分析入口留给第 6 阶段。自动流水线未实现。

Phase 3 从 7f844d0 开始。评测表格、指标、筛选接口和 3 份测试已更新。EXP-0011 的 512 行中 FL 128 行，复制原值一致。六项 Python、三项 Node、Chromium 通过。外观弹窗离场初测失败，改为 150ms 离场后桌面和手机动效检查通过。子代理遇到额度限制，主代理接手剩余 4–8。分析 JS 尚需补全。

续行约定：主代理仅统筹、审阅和验收，实际开发、测试、提交交由一个 Sol High 子代理执行。继续使用当前有效的阶段和验收结果。新版完整需求保存在本地 `runs/wb2-1213/request-v2.txt`。

从 `99f672b` 切换到独立分支 `workbench/research-2`，此前四个本地提交仍在 main，原七份工作区修改保留。

Phase 6 完成 EXP 内分析工作台及其统计接口。真实 EXP-0011 四份 128 场景修订通过筛选、配对、失败案例下钻和论文图表下载。定向 Python 回归 24 项通过，Chromium 桌面与窄屏通过。SVG 保留统计图形的矢量元素，时频谱和 PDF 使用栅格。历史方案缺少可还原的输出时进入参考场景，未经核验的历史计时保留在原始导出字段。证据见本地 `runs/wb2-1213/phase6/`。接续核验 Phase 5 尚未提交的音频改动，完成 Phase 4、7 和 8。

Phase 5 完成车厢二维测距、四区空间布局、共用播放时钟、跨 MIC 配对试听及信号分析。隔离 Chromium 在真实六麦与八麦场景经显式 CPU 操作验证 A/B、增益、矩阵和分析，八页四种视口回归通过。Python 137 项与 Node 6 项通过。单独验证了隔离训练后的 CNN 验证场景链接。训练浏览器全流程的旧续训选择器交 Phase 4 修复。

Phase 4 完成 EXP-0012 总览、任务历史及日志、训练预检查、模型来源、数据集质检统计和 EXP 手动阶段入口。真实八麦与六麦组各预览 1,000 步，同一划分摘要与物理 M0，所选 GPU 0 正忙。Chromium 总览、任务、训练与数据集截图保存在本地 `runs/wb2-1213/phase4/`。隔离 CPU 浏览器覆盖服务重启、停止、续训、首次归档、自动追加、显式评测和缓存管理。定向 Python 13 项通过。训练阶段衔接和评测均由用户明确操作，通用自动流水线待开发。下一步实施 Phase 7。

Phase 7 新增成果演示与场景实验室。已实现有序方案、独立全屏、模型与指标选择，以及隔离的正式配置几何、索引素材、模板、小批量 CPU 模型与四区分析。演示实际输出读取场景缓存，探索运行写入独立目录并可关联实验。验收证据见本地 `runs/wb2-1213/phase7/`。
