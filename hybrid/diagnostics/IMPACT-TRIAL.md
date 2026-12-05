# 工程候选：独立词法召回与向量交叉评分

本方案基于现有VexDB-Lite原生图索引和PostgreSQL存储，不增加模型或独立搜索服务。正式1.12接口和默认配置不变，新路径必须显式安装和调用。

## 问题与改动

原快速混合只在向量前100中补BM25，无法补回池外文档；全量倒排扫描和对ANN100逐篇补分又明显增加耗时。本次将词法候选生成改成按impact顺序访问倒排，限制每词候选数，在全库独立召回，然后只为少量选中词法候选补完整BM25，并计算其真实向量距离。

新增 `postings_impact_idx(term, impact_value DESC, doc_id) INCLUDE(tf, impact_doc_len)`；原doc_id辅助索引替换为 `(doc_id, term) INCLUDE(tf, impact_doc_len)`，保留删除/FK访问前缀。索引由PostgreSQL维护，采用常规事务、MVCC和WAL；没有自建内存索引或查询结果缓存。

`impact_value = tf*2.2 / (tf + 1.2*(0.25+0.75*doc_len/anchor_avgdl))`，固定anchor只用于候选顺序。词项从实时全局统计中按IDF选取；每词读取有界的高impact前缀。词法候选经完整查询词BM25评分，使用实时N、DF、avgdl。新增词法候选得到真实向量分数，ANN距离不重复计算；最终采用余弦+饱和BM25或交叉评分后的加权RRF。

此处借鉴impact访问及倒排截断思想，不是Seismic的聚类/summary实现，也不是精确WAND。候选阶段最多返回 `max_terms*(per_term+1)` 行；完整补分和MVCC可见性检查的I/O另计，不能把逻辑行数上限当作物理磁盘读取保证。只对词法候选计算BM25，其余文档的词法零贡献不代表真实BM25为零。Index-only scan也取决于visibility map，频繁写入时可能回表。

## 安装与回退

先在已初始化的语料副本上验证，在显式维护事务中调用：

```python
from hybrid_client.impact import install_impact, search_impact, ImpactOptions

install_impact(conn)
conn.execute('VACUUM (ANALYZE) vexdb_hybrid.postings')  # autocommit连接，事务外
conn.execute('SET vexdb.ef_search=100')
conn.execute('SET statement_timeout=5000')
ids = search_impact(conn, encoded_vector, tokens, options=ImpactOptions())
```

安装会锁写、回填posting字段、重建辅助索引，必须安排维护窗口或使用副本，不声称在线无锁迁移。安装在单事务中完成，失败回滚；重复安装报错。`uninstall_impact(conn)`恢复原同步触发器和doc_id索引，保留语料/词频/统计数据。不会更新扩展版本或原生动态库。

数据改动通过新普通触发函数 `sync_impact_postings` 在原文档事务内维护，文档长度归一化每篇只计算一次。原扩展函数 `sync_postings` 保持原样，便于回退；新函数、表、索引和触发器可随普通pg_dump备份。安装会将已有corpus_stats的SELECT授权复制到anchor元数据表，普通写入角色不需要额外管理员权限；新角色仍需按既有语料权限配置。

`impact_status(conn)`返回anchor、当前avgdl、比率和索引大小。平均文长显著漂移时，可在维护事务中执行 `hybrid_client/sql/impact_reanchor.sql`；该操作会更新索引，并锁写，不自动运行。实际应用需要按自身质量监控决定维护阈值。

查询为invoker权限，最终结果经过docs的RLS；DF/avgdl仍是全局统计，不是租户独立统计。业务category过滤继续使用原search接口。向量为调用方预编码的floatvector字符串，token必须与语料一致。ef和timeout由连接所有者设置，事务连接池需要可靠的配置/复位策略。数据库异常直接返回，不静默伪造成功或改变事务后重试。

## 验证与评测

验证在 `tests/impact_api.py` 与 `impact_security.py`；已覆盖独立BM25计算、候选池外补召回、两种补分访问路径、事务安装失败回滚、增删改及回滚、TRUNCATE、pg_dump/restore后写入、卸载、非所有者RLS、普通角色升级后写入、未提交数据不可见、reanchor回滚。均使用专用夹具数据库。

完整开发评测：

```bash
benchmarks/.venv/bin/python diagnostics/impact_trial.py \
  --output diagnostics/results/impact-trial-20261203
# 同代码断点续跑
benchmarks/.venv/bin/python diagnostics/impact_trial.py \
  --output diagnostics/results/impact-trial-20261203 --resume
```

覆盖六个现有BEIR子集、Quora100k、MIRACL10k/100k，英文/中文沿用原固定embedding，不下载新模型。各集按qid哈希分半，只在校准半集选择40个预定义混合配置；全部九个配置冻结后才执行评估。过去多轮已使用这些公开集，故本轮为开发评测，不能称独立业务盲测或完整BEIR排名。

六条同轮路径：原生ef100、原生默认ef64、原1.12混合、新impact词法单路、质量优先混合、延迟优先混合。单/16客户端、三轮、每组至少2048请求，共324组；每方法只返回Top10 ID，计时含SQL/本机传输/结果映射，排除模型推理和分词。传统全量BM25额外跑一次评估质量参考，超时计零并明示，不将其单次参考耗时与三轮QPS混算。

真实混合两配置即使失败也保留；部署策略单独指向原生或混合，禁止对相同执行路径重复跑出噪声后宣称算法提升。新旧向量候选池、并集召回、ANN100外新增相关文档逐查询记录。记录构建时间、index大小、数据库大小、代码字节数、EXPLAIN buffers以及固定代码快照。

主性能评测结束后，在Quora20k/100k的专用负载副本上追加200QPS、Poisson/burst、四并发写入者，每方法/负载一分钟，共8组；计入排队、SQL错误、拒绝及未发送请求，检查DF/总长度/impact文长一致性。睡眠时钟异常不作为有效成绩。该短测补齐本轮读写检查，不替代生产长稳测试或此前30分钟测试。

达标门槛为两项质量观测不降、QPS至少+5%、P95至少-5%；同时报告相对ef64的结果、配对bootstrap区间和全部负例。正式默认不自动切换，未指定业务SLO、未做新业务盲测及跨平台验证时不宣称工业级认证。

参考：[PostgreSQL 18 covering/index-only scans](https://www.postgresql.org/docs/18/indexes-index-only-scans.html)；[SIGIR2024 Seismic](https://arxiv.org/abs/2404.18812)。
