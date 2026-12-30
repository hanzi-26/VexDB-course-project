# VexDB 混合检索模块

基于上游 VexDB-Lite，增加 BM25 与向量融合及 Python 客户端。当前本地验证目标为 PostgreSQL 18 / Linux ARM64。原生算法及引擎适配层保持上游布局；SQL 实现继续放在 `../vexdb_pg/sql/`，升级版本链为 1.2 → 1.12。

## 目录与职责

| 路径 | 职责 |
| --- | --- |
| `../common/` | 上游共享向量索引内核 |
| `../vexdb_pg/` | PostgreSQL 插件及混合检索 SQL 升级链 |
| `../vexdb_duckdb/`、`../vexdb_sqlite/` | 上游引擎适配层 |
| `hybrid_client/` | 可安装客户端；search 为正式入口，budget/impact 为实验接口 |
| `tests/` | SQL 回归、API、安全与升级验证 |
| `benchmarks/` | 数据集准备、指标核对与基准评测 |
| `diagnostics/` | 性能分析、实验路径及模型下载工具 |
| `baselines/` | 竞品适配器、容器配置和第三方工具许可 |
| `docs/` | 历史设计说明，不作为当前安装入口 |

## 构建与安装

在仓库根目录构建 PostgreSQL 插件，依赖与平台要求见根目录上游 README：

```bash
cmake -B build/pg vexdb_pg/ -DCMAKE_BUILD_TYPE=Release
cmake --build build/pg -j
sudo cmake --install build/pg
```

PostgreSQL 启动配置需要 `shared_preload_libraries = 'vexdb_lite'`。新数据库执行：

```sql
CREATE EXTENSION vexdb_lite VERSION '1.12';
SELECT vexdb_hybrid.init_corpus(768);
```

已有数据库先备份并在副本验证，再执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.12'`。升级会调整表的扩展归属并创建类别索引，需预留 DDL 锁的维护窗口。

若已有包含原生插件的 PostgreSQL 18 基础镜像，可以从仓库根目录安装 SQL：

```bash
docker build -f hybrid/Dockerfile --build-arg BASE_IMAGE=vexdb-lite-course:pg18 -t vexdb-lite-course:hybrid-1.12 .
```

基础镜像需预装原生 vexdb_lite 动态库；该 Dockerfile 只安装控制文件和 SQL，不包含预编译二进制。

## Python 客户端

```bash
python3 -m pip install ./hybrid
# 可选模型依赖
python3 -m pip install './hybrid[embedding]'
```

```python
from hybrid_client import SearchOptions, search

# conn 为 psycopg 连接；query_vector 的维度与语料一致。
hits = search(conn, query_vector, ['database', 'search'],
              options=SearchOptions.profile('balanced'), category=None)
```

默认配置仅来自 `hybrid_client/profiles.json`。核心客户端不加载 Torch；BGEEncoder 需要明确模型配置和本地权重，参考 `embedding-profile.json`。写入语料时，正文、分词、向量应在同一事务更新。

正式 `search` API 在向量候选窗口内补充 BM25，没有独立全库词法召回。预算 0 为纯向量；未补分不表示真实 BM25 为零。类别过滤不是租户授权。`impact` 提供独立词法召回实验，需显式安装到语料副本，不改变正式默认接口。

## 验证

从仓库根目录运行不依赖数据库的数据核对：

```bash
python3 hybrid/tests/dense_bound_math.py
python3 hybrid/tests/test_load_accounting.py
```

SQL 回归使用已有、装好插件的 Docker 容器，会创建并清理独立测试数据库：

```bash
bash hybrid/tests/run.sh vexdb-hybrid-pg18
```

`tests/api112.py`、`tests/release112.py` 等集成验证需数据库与额外依赖；部分实验脚本会重建指定的实验库，应使用专用环境。评测命令以 `hybrid/` 为工作目录，安装 `benchmarks/requirements.txt` 后运行对应脚本。连接优先使用 `PGPASSWORD`，也支持模块根目录 `.vexdb-pg18.env`；参考 `.env.example`，真实密码不入库。

模型、数据集、实验结果、虚拟环境、数据库和本地工具二进制不随代码发布。历史诊断文档中的结果路径只描述本地实验，不代表仓库包含对应证据。跨平台、百万规模及业务 SLO 仍需独立验证。

## 来源与许可

上游基线提交：`9d11ac28513d251a325e70acd88ad7a018487383`。上游许可见 `../LICENSE`；第三方工具保留各自许可。竞品 Dockerfile 的 `src/pg_textsearch-1.6.0` 需要自行准备对应版本源码（不随本仓库发布）。`baselines/tools/trec_eval` 需按该目录说明自行编译。目录整理不更改原生算法、SQL 评分公式或默认检索参数。

## 原始混合的等价执行优化

`hybrid_client/original_exact.py` 保持原1.12 balanced的候选、BM25、归一化与同分规则，提供point、forward、doc_batch和term_batch四种物理访问路径。`search_original_profile` 使用冻结的无标签计时校准策略选择访问计划；原 `search` 接口和默认配置保持不变。不自动安装索引，实验使用测试库已有的覆盖索引。

```python
from hybrid_client.original_exact import search_original_profile
hits = search_original_profile(conn, vector, tokens, policy=policy)
```

从 `hybrid/` 目录执行 `python diagnostics/original_exact_trial.py --output diagnostics/results/<新目录>`，再运行 `python tests/original_exact_api.py` 和 `python diagnostics/audit_original_exact.py diagnostics/results/<目录>`。实验仅适用于专用测试环境，需要既有语料、查询向量缓存和依赖。脚本校验排名/分数等价，覆盖过滤、RLS和边界参数，并输出P50/P95/P99分析所需的逐请求延迟。

同时保留 `preserved.py`、`preserved_optimized.py` 及相关对照脚本，记录之前候选/融合改造的负例；它们不替代原始混合。完整实验流程见 [PRESERVED-TRIAL.md](diagnostics/PRESERVED-TRIAL.md)。原始实验结果仍按仓库规则留在本地；代码存在不等于已通过上游完整CI或正式发布验收。

## 并发准入与安全回退

`hybrid_client/guarded.py` 在原始排序保持的基础上提供可选门控：分别在单连接/16并发校准中检查吞吐、P95、P99，冻结后仅在合格配置启用物理访问优化。未知版本、参数契约不匹配、分类过滤、未校准查询分桶回到原始API；原接口回退提前执行，避免重复参数拷贝。数据库错误不隐藏。

`diagnostics/guarded_trial.py` 对原始、固定优化、门控三条路径做同轮消融；`diagnostics/audit_guarded.py` 核对质量与尾延迟并保留未通过结果；`tests/test_guarded.py` 无需数据库即可核对回退和错误透传。试验需先准备既有专用语料、向量缓存及上一阶段冻结文件。校准通过不等于生产延迟保证，部署前须重新验证硬件、数据与负载。

## 0.2.0rc1 服务端等价路径

候选包说明见 [RELEASE.md](RELEASE.md)。新增 `server_exact.py` 和显式安装的四个invoker/STABLE函数，在服务端复用原始参数校验与评分契约，减少客户端重复解析和传输层包装开销；原search接口与默认配置不变。

本地候选包已在PG18/Linux ARM64与CPython3.14验证；提交c839a24的CI现场构建wheel也已在Python3.10–3.14/Linux ARM64实际连接PG18，每版本146项集成检查通过。CI wheel与本地wheel分别记录构建与哈希证据。性能优化仅按实际通过的工作负载/并发启用，P99退化场景保留原接口。模型、数据库、凭据及本地发行证据不入仓库。

`tests/package_release.py` 离线构建并验证干净环境升级、回滚和安装后接口，需要本地dist/中的上一版0.1.0 wheel；`tests/server_exact_soak.py` 创建并清理随机命名测试库，执行120秒并发一致性验证。它是功能压力检查，不是生产长稳容量测试。

正式版验证工具包括 `diagnostics/release_longrun.py`（独立重建真实语料、开放到达率、排队/拒绝统计和有界写入）、`diagnostics/scifact_release.py`（未用于此前调参的公开集，固定doc_batch不重新调参）、`tests/python_matrix.py`（安装wheel后跨Python版本、目标PG服务实测）。需自行准备公开语料及已有缓存向量；结果不随代码发布。CI中的Hybrid client wheel工作流独立执行客户端测试与安装包导入，不能替代PG18/ARM64本地集成证据。

原生向量fork继承的模板复制限制见RELEASE.md；验证重建隔离语料库，不对源库执行清零、修复或覆盖。

补充验证须同时报告质量与性能：SciFact固定doc_batch即使排名等价也可能显著慢于原接口，不能作为通用默认策略。目标矩阵镜像下载、远端CI状态读取失败均应标为未完成，而非兼容性通过。`diagnostics/finalize_release_validation.py` 汇总持续负载、额外公开集和矩阵的实际状态，不自动批准稳定版。

访问成本泛化与索引布局控制的新汇总见 [2026-12-11 实验结论](diagnostics/EXPERIMENT-20261211.md)，复现实验入口见 [实验协议](diagnostics/ACCESS-COST-PROTOCOL.md)。一致协议重跑中，自适应路由仅通过4/14个性能场景；索引对照确认覆盖布局可消除批量读取回表，但需要额外空间，部分并发P50和轮间稳定性仍未改善。保留原始接口及默认配置，不据此批准通用路由或稳定版。汇总报告包含全部负例及单独标明的历史原生VexDB/embedding/BM25基线；逐请求数据、缓存向量、数据库和凭据仍只留本地。

[2026-12-12补充验证](diagnostics/RELEASE-PROGRESS-20261212.md)补充了Python3.11安装后PG18集成和八分钟有界写入对照，修正默认版本升级spec的过期预期，并新增PG18/Linux ARM64的Python3.10–3.14实际数据库集成CI。远端工作流须以实际运行结果为准。持续写入下覆盖索引批量路径的P95收益未达到门槛，默认仍保留原始接口。

远端整体回归与PG18/ARM64运行矩阵已确认通过，见[CI实测证据](diagnostics/CI-CONFIRMED-20261212.md)。旧失败与未完成记录作为历史保留。

[原始混合计划复用实验](diagnostics/PLAN-CACHE-20261212.md)只改变临时克隆函数的内部计划缓存模式，七域1,074条查询排名/分数一致，43,008次请求中11/14个场景达到联合性能门槛。NFCorpus单连接和Quora单/16并发仍未通过；实验没有加入SDK默认路径，过滤/RLS/边界参数及该模式的持续写入仍待验证。该结果独立于此前覆盖索引优化，不宣称普遍加速。

本轮收尾后，冻结清单见[FROZEN-0.2.0rc1.json](FROZEN-0.2.0rc1.json)，交付范围、默认回退及最终边界/写入结果见[冻结交付说明](FROZEN-RELEASE-20261212.md)。计划复用原型通过新增本地过滤/RLS/非法参数与有界写入检查，但继续隔离于发布wheel；三个尾延迟负例和未知上下文不启用。CI新增包内哈希与默认回退检查，默认配置冻结，后续修改须重新审查。

## 0.3.0rc1 可调用计划复用接口

0.3.0rc1 新增显式审批上下文的计划复用API；此前0.2.0rc1及其冻结wheel继续保留作为历史与回滚目标。原始search、模型、候选和融合默认值不变。使用方法、安装契约及回退规则见[当前候选说明](RELEASE.md)。

也可从模块目录使用已安装包演示：配置libpq的PGHOST/PGPORT/PGUSER/PGPASSWORD/PGDATABASE后执行`python examples/plan_cache_demo.py install`；查询命令支持`--vector`、`--terms`和`--context`，默认无批准上下文，输出实际选择原因；只有经过自行校准后显式提供`--approved-context`才可能使用新路径。`uninstall`只删除可选函数。


## 0.3.0rc2 固定参数 SQL 特化

当前候选包增加单独安装和批准的 `search_balanced`。它按 PostgreSQL 清洗后的词数选择点查或正向扫描，保留 ANN 候选的显式重排。原有 `search` 和计划复用授权不变。接口和回滚步骤见[安装说明](RELEASE.md)，验证和限制见[本地复测](VALIDATION-0.3.0rc2.md)。

## 自适应图索引距离复用

[实测结果与复现步骤](BENCHMARKS.md)包含七个 BEIR 数据集和 SIFT-1M 的同索引比较、输入哈希及运行命令。
