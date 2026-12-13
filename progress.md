# 执行进度

起点 7f8797e，main。原有修改包括 AUDIT、B18-GUIDE、console.js、evaluations.py、results.py、test_training_console.py 和 training_console_browser.cjs。本地 runs/wb2-1213 留存原差异和截图。当前提交以 git log -1 为准，逐次文件见 git show --stat。

Phase 0 已启动主入口，核查八路由、19 份档案、5 个生成版本。未检测到项目训练，两卡各占用 18974 MiB。基线 Chromium 首轮缺中文字形，已用现存 CJK 字体重拍。下一步执行 1、2，后续见 task_plan.md。

Phase 1 从 7514947 开始。app.html、app.js、shell.js、app.css、models.js、server.py 与 tests/workbench_shell.cjs 完成导航、搜索、外观和状态反馈。Chromium 通过系统主题、保存恢复、快捷键、断网及错误重试。开发服务曾因提前登记未落盘静态文件启动失败，已恢复。后续按阶段同步白名单和文件。

Phase 2 从 5866aa8 开始。pages、groups、research、exp.css 完成 EXP 标签与组管理。experiment_workbench_browser.cjs 在真实 EXP-0012 验证键盘、卡片、表格、复制和配置差异，拦截写入。分析入口留给第 6 阶段。自动流水线未实现。

Phase 3 从 7f844d0 开始。评测表格、指标、筛选接口和 3 份测试已更新。EXP-0011 的 512 行中 FL 128 行，复制原值一致。六项 Python、三项 Node、Chromium 通过。外观弹窗离场初测失败，改为 150ms 离场后桌面和手机动效检查通过。子代理遇到额度限制，主代理接手剩余 4–8。分析 JS 尚需补全。
