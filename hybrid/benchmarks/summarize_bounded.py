"""Write the benchmark report from measured bounded-search results."""

import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
labels = {
    "vector": "纯向量", "bm25": "全库 BM25", "full_rrf": "全量加权 RRF",
    "window_rrf": "窗口 RRF", "bounded_rrf": "预算 RRF",
    "bounded_linear": "预算线性融合", "calibrated": "校准后的有界检索",
}
lines = [
    "# VexDB-Lite 1.9 有界混合检索实测", "",
    "单机单连接 SQL 执行及取回结果，向量预生成，ef_search=100。",
    "历史 1.9 数字使用指数增益 nDCG，官方线性增益复核见 standard-metrics.json。1.10 汇报使用 review110 目录中的复核结果。",
    "BEIR 使用既有子集，查询按 ID 哈希对半拆分。训练侧最多 30 条查询选择预算、权重和融合方法，另一半测量。",
    "所有方法使用同一批留出查询，计时包含真实 SQL。参数搜索范围为预算 0/128/512、文本权重 0.1/0.2/0.5/0.65、RRF 或线性融合。",
    "窗口为 100 个向量候选。固定预算方法为 512 条补召回倒排记录，文本权重为 0.2。校准结果依赖语料。",
    "本次增加4,487 字节 SQL，复用原有 4,536,936 字节动态库，无新增运行库和持久索引。统计、倒排和向量数据另占空间。", "",
]
for name in ("nfcorpus", "quora", "trec-covid"):
    path = root / name / "summary.json"
    if not path.exists():
        continue
    s = json.loads(path.read_text())
    lines += [f"## {name}", "", f"文档 {s['documents']}，留出查询 {s['queries']}，校准查询 {s['calibration_queries']}。",
              f"选定预算、文本权重、融合方法为 {s['selected']}。", "",
              "| 方法 | nDCG@10 | Recall@10 | P95 ms |", "|---|---:|---:|---:|"]
    for method, m in s["methods"].items():
        lines.append(f"| {labels[method]} | {m['ndcg@10']:.4f} | {m['recall@10']:.2%} | {m['p95_ms']:.2f} |")
    lines += [""]
path = root / "miracl-100k/summary.json"
if path.exists():
    s = json.loads(path.read_text())
    lines += ["## MIRACL 中文 100k", "",
              "开发集 393 条查询加 24 条受控标识符查询。标识符样本的结果依赖其构造。", "",
              "| 查询组 | 方法 | nDCG@10 | Recall@10 | P95 ms |", "|---|---|---:|---:|---:|"]
    for group in ("miracl_dev", "keywords", "mixed"):
        for method, m in s["groups"][group]["methods"].items():
            lines.append(f"| {group} | {method} | {m['ndcg@10']:.4f} | {m['recall@10']:.2%} | {m['p95_ms']:.2f} |")
lines += ["", "## 方法与验证范围", "",
          "采用两阶段候选重排，并在预算内读取低频词完整倒排列表。候选内对全部查询词精确计算 BM25，候选生成属于近似检索。",
          "执行计划随实际参数生成。回归覆盖升级、空词、类别过滤、词项补召回及候选内分数正确性。",
          "预算约束候选与倒排扩展规模，墙钟延迟随硬件、查询长度和并发变化。本轮属于功能与单连接性能验证，生产并发和故障恢复需另测。", "",
          "方法参考 Elastic 的固定窗口二阶段重排和稀疏倒排查询的剪枝思路。",
          "[Elastic rescore](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/rescore-search-results) · "
          "[Milvus sparse inverted index](https://milvus.io/docs/sparse-inverted-index.md)", ""]
(root / "summary.md").write_text("\n".join(lines))
