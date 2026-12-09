# 保留基线候选的混合检索

新增接口在 `hybrid_client/preserved.py`，沿用现有语料、倒排索引与向量索引，无需迁移。默认保留 ANN100 和精确 BM25 Top100；调用方保持 `ef_search=100`。此接口不替换原 `search` 或 `search_impact`。

```python
from hybrid_client.preserved import PreservedOptions, search_preserved

options = PreservedOptions()  # exact BM25 + ANN, branch-rank RRF
ids = search_preserved(conn, encoded_vector, tokens, options=options)
# Existing impact index required for approximate lexical retrieval:
options = PreservedOptions(lexical_source='impact', lexical_candidates=100)
# Same union, both scores evaluated for every candidate:
options = PreservedOptions(lexical_source='impact', fusion='cross_rrf')
```

`rrf` 只使用两路各自的原始排名；单路入选者不获得另一分支贡献，也不读取词法新增候选的向量。`cross_rrf` 在完全相同并集上，按全部查询词计算每篇BM25，并为词法新增候选计算向量距离，然后对两路分数重新排名。它是质量/成本消融，不能与标准RRF混称。两种方法都去重并排除指定文档；同分按内部doc_id确定顺序。

精确BM25沿用现有 `bm25_search`，仍可能很慢。impact仍是截断倒排的近似召回，不能宣称词法候选等同于精确BM25。候选并集召回只相对实际入选集合单调，最终Top10质量不保证单调。RLS约束由调用者权限下的docs访问执行；统计仍是全局统计，候选预算不是按租户保证补满。

## 顺序

1. 固定ANN100/ef100，独立召回精确BM25 Top100与impact Top100，记录两分支和并集召回。
2. 同一impact并集，对比原始分支RRF与全并集交叉补分RRF。
3. 导出真实Top10查询的 `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)`，保留CTE时间、循环数、返回行数、缓冲区读写。CTE时间包含子工作，不相加；EXPLAIN不是QPS样本。
4. 保持ANN不变，只在校准半集对impact词法预算20/50/100、权重0.1/0.3/0.5/0.7/0.9校准；所有域先冻结配置，再看留出结果。优先选择同时达到纯向量和精确BM25两质量指标的近似配置；没有合格配置则保留质量最高负例，标记不合格。当前速度选择以校准池抓取中位耗时做代理，最终独立Top10三轮性能验证才支持性能结论。

## 运行

```bash
python tests/preserved_api.py
python diagnostics/preserved_trial.py \
  --output diagnostics/results/preserved-20261206-v2 \
  --datasets fiqa nfcorpus arguana scidocs trec-covid quora
```

仅查询既有专用 `vexdb_impact_*_20261203` 测试库，连接设为只读；不复制/修改正式数据库。使用共享runner锁避免与既有试验并行。代码快照和哈希、校准/留出qid、全部候选及分支排名、全部质量负例、三轮性能原始请求都会落盘。失败保留错误并中止。

性能包括单/16客户端、三轮每轮512请求，返回Top10；预热不计入wall，按最慢worker时长计并发wall。三轮QPS用总请求/总wall，P95合并原始延迟，非平均P95。原fast、ANN100、标准RRF100、交叉RRF100、校准选中配置同轮对照。逐次验证计时返回ID与质量评估一致。精确BM25抓取仅一次质量参考，不混入吞吐表。

目前复用多轮开发数据、缓存embedding，不含分词和模型推理，不构成业务盲测、完整BEIR成绩或包含embedding推理的端到端部署结论。不将无质量收益的查询强制切到混合路径；默认路径的改变需要有明确测量收益。

## 完成后的独立审计

```bash
python diagnostics/audit_preserved.py \
  diagnostics/results/preserved-20261206-v2
```

审计重新从原始逐查询排名计算质量、核对所有计时查询的覆盖范围、汇总旧fast质量、配对bootstrap区间、三轮合并性能与阶段瓶颈，并明确保留未达标配置。`audited-summary.md`为主要结果入口，`audited-results.json`保留完整门槛细节。

本轮运行中发现原生Top10与候选池在距离同分时排序口径不同，已统一为固定ANN101读取、排除自身后按距离/doc_id取Top10。首轮在查看任何留出结果前中止；v2仅复用检索代码未变的五域校准记录，保留原始目录和source快照，Quora重新校准。没有根据留出结果重新选择配置。

## 等价执行优化

阶段计划发现交叉评分对词法候选重复计算完整BM25，因此新增 `hybrid_client/preserved_optimized.py`：词法入选者复用已有完整BM25，只给向量独有候选补分。支持逐词点查 `point` 和按候选ID数组走覆盖索引的 `batch`。候选预算、分数、融合排名都保持不变；读取的数据仍来自同一SQL快照。

```python
from hybrid_client.preserved_optimized import search_preserved_optimized
ids = search_preserved_optimized(
    conn, encoded_vector, tokens,
    options=PreservedOptions(lexical_source='impact', fusion='cross_rrf'),
    scoring_path='point',
)
```

执行 `diagnostics/preserved_execution_trial.py --output diagnostics/results/preserved-execution-20261206`，先在每域32个校准查询上选择原计划/point/batch执行路径，再在全部留出查询上核对完整并集的ID、分数、排名相同，最后三轮单/16客户端比较Top10性能。所有域采用相同ANN100/impact100与等权交叉RRF，单独验证执行优化，不把它与调权收益混合。`frozen-profiles.json`保留按校准选择的执行路径；原实现有时可能更快，应允许回退。

接口验证包括独立BM25参考、候选保留、空/OOV/重复词、自身排除，以及四条查询路径和两种优化在非所有者RLS下的等价结果；安全夹具在独立数据库内事务回滚。

执行优化完成后运行 `audit_preserved_execution.py <结果目录>`，按校准冻结路径计算三轮合并性能，禁止按留出性能挑选路径。`preserved_e2e.py --quality <第一轮结果> --execution <执行优化结果>` 另用本地BGE128模型做小样本CPU实时编码延迟诊断：每域6个固定留出查询、三轮、每次真实编码，报告编码、检索与总延迟；不与缓存向量QPS混算，也不据此宣称完整端到端吞吐。该诊断必须在吞吐测试结束后运行。

本轮校准六域均选中batch；调用时可显式传 `scoring_path='batch'`。batch也优化标准RRF的词法候选完整补分，不增加向量读取。正式默认API及旧候选配置不随试验结果自动改变。

## 统一质量与性能表

`unified_retrieval_comparison.py --output <新结果目录>` 对六域的同一留出查询重新执行六种路径：原生向量ef64、纯embedding ef100、精确纯BM25、原始Our Hybrid 1.12 balanced、旧Impact fast、新冻结配置+batch。全部返回Top10；单/16客户端各三轮，每轮每个查询一次，轮换方法顺序。计时排除分词和embedding推理。25–150条查询的完整循环是短测，快路径单轮可能不足1秒，不替代长稳吞吐验证。

输出 `summary.md`、`comparison.csv`、`summary.json` 和全部原始请求，所有表同时展示 nDCG@10、Recall@10、QPS、P95。纯BM25的QPS来自真实三轮完整查询循环，不由旧单次参考外推。`--resume`只复用源码哈希一致的已完成组；重复轮次和跨连接的同query返回ID必须一致。原生组仅执行向量SQL，原始混合指现有API逻辑，不是拿不同历史版本二进制/不同机器成绩拼表。
