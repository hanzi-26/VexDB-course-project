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
