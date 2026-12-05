# 同语料 BM25＋Embedding 跨系统基线

隔离部署、评测代码和输出都在本目录；VexDB 插件核心代码不在这里。镜像下载日期：2026年11月25日。正式测试计划为 **7个系统 × 6组BEIR子集 = 42组**，每查询3轮。

## 系统与实现

| 系统 | 固定版本 | BM25实现 | 向量实现 |
|---|---|---|---|
| pgvector＋pg_textsearch | 0.8.7＋1.6.0，PG18 | pg_textsearch BM25索引 | pgvector HNSW |
| ParadeDB | 0.27.1，PG18 | pg_search/Tantivy BM25索引 | 官方镜像自带pgvector 0.8.6 HNSW |
| Qdrant | 1.20.2 | BM25稀疏向量倒排，服务端IDF modifier | HNSW |
| Milvus | 3.0.6 | 原生BM25 Function＋SPARSE_INVERTED_INDEX/DAAT_MAXSCORE | HNSW |
| Weaviate | 1.41.0 | 原生BM25倒排索引 | HNSW |
| Elasticsearch | 9.5.7 | Lucene BM25 | 未量化float HNSW |
| 我们的VexDB | 1.11，PG18 | 当前插件B-tree postings＋BM25 | vexdb_graph |

Milvus依赖etcd3.5.25、MinIO RELEASE.2024-12-18T13-15-44Z。其整个部署栈一起统计大小和内存，资源配额合计4CPU、6GiB。其余系统每个4CPU、6GiB。

Qdrant使用可精确表达静态语料BM25的稀疏向量：文档值为 `tf*(k1+1)/(tf+k1*(1-b+b*dl/avgdl))`，查询各词权重1，由Qdrant服务端应用全局IDF；不使用神经稀疏模型。静态avgdl在统一导入阶段计算，持续写入时需要重新处理该归一化，这不是动态写入功能评测。

## 统一协议

详见[protocol.json](protocol.json)。所有系统使用相同文档顺序、相同MiniLM-L6-v2 384维缓存向量、相同qrels和固定抽样种子。英语文本先统一Snowball词干化，服务端采用不去停用词的whitespace/simple分析器；BM25 k1=1.2、b=0.75。各引擎词频/长度编码、IDF与同分排序仍可能存在实现差异，不声称逐分数一致。

每路取51条，移除BEIR中的查询自身文档，再保留50条。统一客户端等权RRF(k=60)，评估Top10。纯BM25、纯向量同样取50候选后评估前10，避免把Top10耗时与混合的Top50开销混淆。向量m=16、ef_construction=128、ef_search=100；这些参数名在不同引擎中不保证相同ANN召回，结果需结合纯向量质量一起读。

延迟为单客户端、本机调用下，两路串行请求耗时之和加公共RRF耗时，包含SDK/JSON、网络往返、结果ID转换，排除embedding推理、语料导入和指标计算。不等同于各家原生并行hybrid API的峰值性能。预热20条，每查询3轮；分路顺序轮换。仅一个被测系统运行，原有BEIR评测进程在本轮期间暂停并在正常退出或SIGTERM时自动恢复。不要使用 `kill -9`，紧急恢复命令记录在结果目录paused-processes.json。

额外的`bounded111`仅用于观察现有VexDB优化算法，保留其RRF k=30、向量候选50、posting_budget=128、text_weight=0.5。这一行算法不同，不代替与其他系统公平比较的`hybrid_rrf`。

NFCorpus、ArguAna使用完整语料；其余数据集上限20000文档，并保留抽样查询的相关文档；查询上限300，TREC-COVID实际50。**这是本机固定BEIR子集对照，不是官方完整BEIR排行榜**。指标为官方trec_eval线性增益nDCG@10、Recall@10。首轮逐查询与NIST trec_eval核对，保留TREC格式与原始输出。

## 运行与进度

```sh
# 在项目根目录：后台运行全部组；已完成组自动跳过
benchmarks/.venv/bin/python baselines/launch.py

# 当前进度、逐条日志、自动更新的对照表
cat baselines/results/shared-rrf-v1/status.jsonl
tail -30 baselines/logs/shared-rrf-v1.log
cat baselines/results/shared-rrf-v1/summary.md

# 单组重现；使用独立输出目录
benchmarks/.venv/bin/python baselines/run_benchmark.py \
  --engines qdrant --datasets nfcorpus --output baselines/results/single-qdrant
```

runner.lock阻止同时启动多个本评测任务。容器只监听127.0.0.1，使用专用容器名和专用数据卷；不会改写现有业务数据库。只允许本评测进程操作本目录定义的Compose项目。

## 大小口径

- `resources_after.containers[].docker_cli_image.Size`：Docker CLI显示的镜像大小；共享层可能重复计入，不等于独占硬盘空间或插件大小。
- `docker_inspect_size_bytes`：Docker image inspect独立报告值，与CLI展示口径在本机containerd存储中不同，保留原值，不混加。
- `data_volume_apparent_bytes`：导入后专用卷逻辑字节数，包含数据、索引、系统目录、WAL和日志；通过只读挂载统计。每数据集使用单独Compose项目和卷，避免前一语料的高水位污染下一组。
- `volume_increment_bytes`：导入前后专用卷差值；WAL增长也在其中，不冒充纯索引大小。
- PostgreSQL的`native.relation_bytes`：目录层面表/索引大小，部分自定义索引可能有额外文件，以卷统计补足。
- `resources_warm`与`resources_after`：运行内存样本。不是完整运行期间峰值内存。

目前只测查询，不包含并发吞吐、冷缓存、更新/删除、崩溃恢复与动态全局BM25统计测试。

## 文件与来源

- `compose.yaml`：隔离服务配置；`Dockerfile.pgtext`：多阶段编译，只把扩展运行文件放进pgvector基础镜像。
- `adapters.py`：原生索引、导入和两路查询；`run_benchmark.py`：统一数据、RRF、计时、官方指标核对和汇总。
- `smoke.py`：独立的小样本接口验证，不属于正式结果。
- `manifests/images.lock.json`：下载时的固定摘要；实际每组再记录所运行image ID。
- `sources/downloads.json`：源文件URL和SHA256；`tools/`：官方trec_eval和许可。
- `results/`、`logs/`：实验产物，排除出核心代码。

官方技术来源：[pgvector](https://github.com/pgvector/pgvector#hybrid-search)、[pg_textsearch](https://github.com/timescale/pg_textsearch)、[ParadeDB](https://github.com/paradedb/paradedb)、[Qdrant稀疏向量](https://qdrant.tech/documentation/concepts/vectors/#sparse-vectors)、[Milvus BM25](https://milvus.io/docs/full-text-search.md)、[Weaviate hybrid](https://docs.weaviate.io/weaviate/concepts/search/hybrid-search)、[Elasticsearch向量索引](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/dense-vector)、[NIST trec_eval](https://github.com/usnistgov/trec_eval)。
