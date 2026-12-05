"""Build an expert-facing report from audited experiment artifacts."""

import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
results=root/"benchmarks/results/review110"
metric=json.loads((results/"standard-metrics.json").read_text())
load=json.loads((results/"load-1024.json").read_text()) if (results/"load-1024.json").exists() else {"results":[]}
lines=["# 基于 VexDB-Lite 的预算约束混合检索扩展", "",
       "技术进展报告，版本 1.10。实验日期为 2026 年 11 月 25 日。", "",
       "## 一、项目定位与当前可汇报结论", "",
       "本项目在 PostgreSQL 版 VexDB-Lite 的 SQL 扩展层实现词法与向量协同检索。向量召回复用上游 vexdb_graph，BM25 使用 PostgreSQL 倒排关系表和事务内维护的统计。新增预算控制、两阶段打分及参数相关的查询计划，使全文匹配量很大时仍能限制候选规模。",
       "当前能够汇报实现方法、复杂度、实际执行计划、准确率、并发读性能和统计一致性。性能结论限定在本机和本报告数据范围内。",
       "本次新增 SQL 升级文件 4,619 字节，继续复用 4,536,936 字节的上游动态库。倒排数据、统计数据和向量索引另占存储，插件代码体积与数据体积分开核算。", "",
       "## 二、方法和工程实现", "",
       "### 2.1 预算约束的候选生成", "",
       "设向量窗口为 M，补召回倒排预算为 B，查询中的不同有效词数为 T。先从 VexDB 图索引获取向量候选，再按词的全局文档频次从小到大选择低频词，要求所选词的累计 df 不超过 B。读取这些词的完整倒排列表，与向量候选取并集。",
       "选择完整列表能避免按 doc_id 取固定前缀造成的文档顺序偏差。选择低频词是一种近似词项选择，可能遗漏只被未选词召回的相关文档。", "",
       "$$\\sum_{t\\in S}df(t)\\le B,\\qquad |C|\\le\\min(N,M+B).$$", "",
       "df 统计与倒排数据在同一事务提交，STABLE 查询在语句快照中读取一致版本。在这一前提下，词法扩展读取的可见倒排记录数不超过 B。垃圾版本、缓冲区访问、索引遍历和锁等待的物理开销仍受数据库状态影响。",
       "候选打分最多执行 T×|C| 次复合主键探测。预算约束可见候选规模，墙钟延迟需通过负载实验验证。", "",
       "### 2.2 全局统计与候选内精确打分", "",
       "候选内 BM25 使用全局 N、df 和平均文档长度，保持与全库 BM25 相同的评分公式。词频由 (term, doc_id) B-tree 定点查找。统计随 INSERT、UPDATE、DELETE 和 TRUNCATE 维护，批量写入按语句汇总。",
       "1.10 将 IDF、平均文档长度预先物化。原先在词和文档的每个命中上重复计算的统计表达式，改为每个查询词计算一次。此项优化保持候选和评分公式，实测逐查询 Top-10 与冻结的 1.9 参考实现一致。", "",
       "### 2.3 查询计划与融合", "",
       "函数设置 force_custom_plan，使窗口、预算和词项的实际参数参与规划。窗口内支持加权 RRF 与 min-max 线性融合。补入候选的向量距离重新精确计算。所有方法调用真实 SQL，计时包含查询执行与取回结果。",
       "NFCorpus、Quora、TREC-COVID 的配置分别为 (B=128, 文本权重0.65, linear)、(B=0, 文本权重0.20, linear)、(B=128, 文本权重0.50, linear)，M 均为100。配置由此前训练侧最多30条查询选出，本次保持冻结。默认API仍提供显式参数以便复现。", "",
       "## 三、评测口径纠正和实验协议", "",
       "此前脚本采用指数增益 2^rel−1 的 nDCG。NIST trec_eval 的 ndcg_cut 使用 qrels 中的相关性分值作为线性增益。对于多级标注语料，这会改变数值。本文全部采用线性增益，不能与此前指数口径直接比较。",
       "已用 NIST trec_eval 逐查询交叉检查 nDCG@10 与 Recall@10，误差限按官方输出的四位小数设置。官方工具源码提交为 45d7f8f0cb7e8449d25c8f1e9d1e9a2d47db9da1。",
       "NFCorpus 使用3633篇文档，Quora和TREC-COVID使用既有2万篇子集。查询以固定哈希拆分，本次留出查询分别为150、150、25。所有正例保留规则沿用既有数据清单，embedding和ef_search固定。",
       "这是开发阶段回放。此前已经查看过这些数据集的汇总表现，冻结参数和查询拆分能限制本轮调参偏差，但仍需新业务样本或独立外部测试检验泛化。", "",
       "## 四、单连接准确率与延迟", "",
       "| 数据集 | 方法 | nDCG@10 | Recall@10 | P95 ms |", "|---|---|---:|---:|---:|"]
names={"vector":"纯向量","bm25":"全库BM25","full_rrf":"全量加权RRF","window_rrf":"窗口RRF",
       "bounded_rrf":"预算RRF","bounded_linear":"预算线性融合","calibrated":"冻结配置的1.10","reference_19":"冻结配置的1.9"}
for name,s in metric.items():
    for method,m in s["methods"].items():
        lines.append(f"| {name} | {names[method]} | {m['ndcg@10']:.4f} | {m['recall@10']:.2%} | {m['p95_ms']:.2f} |")
lines+=["", "以下为相对纯向量的配对 bootstrap nDCG 差值95%区间，按查询有放回抽样5000次。它描述当前留出查询上的不确定性。", "",
        "| 数据集 | 查询数 | nDCG差值95%区间 |", "|---|---:|---|"]
for name,s in metric.items():
    lo,hi=s["methods"]["calibrated"]["delta_ndcg_ci95"]
    lines.append(f"| {name} | {s['queries']} | [{lo:.4f}, {hi:.4f}] |")
lines+=["", "## 五、并发负载和事务验证", "",
        "NFCorpus闭环负载，对每个方法分别使用1、4、8个客户端，每组1024次请求。每客户端预热5次，请求在SQL返回后继续发送。统计取客户端感知延迟。此测试验证短时并发行为，尚未覆盖长时间稳定性和开放式到达负载。", "",
        "| 客户端 | 方法 | 请求数 | QPS | P95 ms | P99 ms |", "|---:|---|---:|---:|---:|---:|"]
for r in load["results"]:
    lines.append(f"| {r['clients']} | {r['method']} | {r['requests']} | {r['qps']:.1f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} |")
lines+=["", "另外使用独立临时库启动4个写入客户端，共提交20个批次。批次包含插入、更新和删除，并额外执行回滚事务。最终180篇文档的N、总词数和每个词的df与实时重算一致，词频统计差异为0。", "",
        "## 六、执行计划与正确性证据", "",
        "| 语料代表查询 | 有效词T | 词法候选词数 | 实际候选数C | 配置上界M+B |", "|---|---:|---:|---:|---:|"]
for name in metric:
    plan=json.loads((results/name/"plan.json").read_text())[0]["Plan"]
    ctes={}
    def visit(n):
        if n.get("Subplan Name","").startswith("CTE "):
            ctes[n["Subplan Name"][4:]]=int(n["Actual Rows"])
        for child in n.get("Plans",[]): visit(child)
    visit(plan)
    summary=json.loads((results/name/"summary.json").read_text())
    limit=100+summary["selected"][0]
    assert ctes["candidates"]<=limit
    lines.append(f"| {name} | {ctes['terms']} | {ctes['affordable']} | {ctes['candidates']} | {limit} |")
lines+=["", "升级回归覆盖已有语料、空查询词、类别过滤、低频词补召回、候选内BM25分数对照及错误参数。新旧实现对比使用同一数据库、同一快照和相同查询参数。代表查询的EXPLAIN ANALYZE保存在各语料plan.json中。", "",
        "## 七、与相关方法的关系及答辩边界", "",
        "固定窗口重排继承二阶段检索的工程思路。Block-Max WAND依据得分上界跳过倒排块，可在满足其条件时保留全库精确Top-K。本项目采用预算选择词项、候选内精确打分，全库候选属于近似范围；尚未实现原生WAND索引访问方法。",
        "当前贡献集中在VexDB-Lite扩展集成、候选预算控制、MVCC统计一致性和可核对的效果—成本实验。将其作为小体积混合检索扩展的阶段性成果汇报有实测依据；跨硬件性能、真实技术文档查询和长期压力测试仍需补充。", "",
        "## 八、复现入口", "",
        "生产实现位于 ../vexdb_pg/sql/vexdb_lite--1.9--1.10.sql。测试和评测代码分别位于 tests 与 benchmarks。",
        "主要脚本为 evaluate_bounded.py、audit_metrics.py、load_bounded.py、concurrent_stats.py。原始排名、参数、逐查询计时、执行计划与指标核对结果保存在 benchmarks/results/review110。",
        "NIST工具为独立评测依赖，其源码位于本机 /tmp/vexdb-trec-eval-20261125。重建时使用报告记录的源码提交。", "",
        "## 参考文献", "",
        "1. Ding, S., Suel, T. Faster Top-k Document Retrieval Using Block-Max Indexes. SIGIR 2011. [SIGIR 2011](https://doi.org/10.1145/2009916.2010048)",
        "2. Bruch, S., Gai, S., Ingber, A. An Analysis of Fusion Functions for Hybrid Retrieval. ACM TOIS. [ACM TOIS](https://doi.org/10.1145/3596512)",
        "3. Thakur, N., et al. BEIR. NeurIPS Datasets and Benchmarks 2021. [BEIR 论文](https://arxiv.org/abs/2104.08663)",
        "4. NIST trec_eval, m_ndcg_cut.c. [NIST 源码](https://github.com/usnistgov/trec_eval/blob/45d7f8f0cb7e8449d25c8f1e9d1e9a2d47db9da1/m_ndcg_cut.c)",
        "5. Elastic. Rescore search results. [Elastic 文档](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/rescore-search-results)", ""]
(root/"VexDB-Lite-技术汇报-1.10.md").write_text("\n".join(lines).replace(chr(92)*2, chr(92)))
