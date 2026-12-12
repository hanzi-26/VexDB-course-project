# 远端CI与运行矩阵确认（2026-12-12）

验证代码提交：`c839a24d94404e6833a9d5c80831f79d3c448997`。两条远端工作流均已实际完成并成功；不是仅据工作流配置作判断。

[整体回归](https://github.com/hanzi-26/VexDB-course-project/actions/runs/48910638862)包含validate、DuckDB、SQLite和PG任务；之前的默认版本预期错误已修复。本轮PG任务完成成功。

[Hybrid client wheel及PG18 ARM64集成](https://github.com/hanzi-26/VexDB-course-project/actions/runs/48910638974)完成成功。五个版本逐一在Linux aarch64安装wheel并连接源码构建的PG18服务，使用-I隔离工作区导入，执行安装冲突、预算、过滤、排名/分数和卸载检查。

| Python | 安装后PG集成用例 | 客户端架构 |
|---|---:|---|
| 3.10.22 | 146 | aarch64 |
| 3.11.18 | 146 | aarch64 |
| 3.12.16 | 146 | aarch64 |
| 3.13.18 | 146 | aarch64 |
| 3.14.10 | 146 | aarch64 |

合计730项用例。日志artifact SHA256：`528a5efb87471c440eaeebb37daec12215ec9290dd2dd7f95ce815e910bc2969`，下载内容与GitHub运行页面公布的摘要一致。CI现场构建wheel，zip元数据/整体哈希不保证等于本地此前wheel；此前本地wheel仍使用自己的哈希和安装/回滚证据，未混为同一二进制包。

此前镜像拉取超时、API限流和旧提交回归失败记录保留为历史证据；当前RELEASE-MANIFEST.json已引用本次通过记录并移除这两项旧阻塞。

这次结果关闭工程CI和目标Python运行矩阵缺口；不改变通用路由仅4/14场景过门槛、覆盖索引写入负载下P95收益不足、真实业务SLO未验收和原生模板复制限制。稳定版仍未批准，SDK默认search未变。

后续计划缓存实验是独立临时函数诊断，尚未作为SDK默认路径，也不属于此次已通过CI的包功能。
