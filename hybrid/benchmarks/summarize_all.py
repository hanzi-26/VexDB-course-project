"""Summarize completed local runs, leaving unfinished groups explicit."""

import json
from pathlib import Path
from statistics import mean, quantiles
import sys


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def cells(metrics):
    return f'{metrics["ndcg@10"]:.4f} | {metrics["recall@10"]:.4f} | {metrics["p95_ms"]:.2f}'


def main():
    output = Path(sys.argv[1])
    print("# 本机检索基准汇总\n")
    print("延迟为同机单连接 SQL 执行与取回结果，embedding 预生成。")
    print("BEIR 最多采样 2 万篇和 300 条测试查询，保留被选查询在原始归档内的全部正例。")
    print("MIRACL 数字基于本地子集。关键词样本为受控测试。\n")
    print("## BEIR 英文跨语料\n")
    print("| 数据集 | 版本 | 文档 | 查询 | 方法 | nDCG@10 | Recall@10 | P95 ms |")
    print("|---|---|---:|---:|---|---:|---:|---:|")
    runs, queries = [], []
    for name in ("nfcorpus", "arguana", "fiqa", "scidocs", "trec-covid", "quora"):
        directory = output / "beir-local" / name
        run = read(directory / "summary.json")
        if run:
            runs.append(run)
            query_path = directory / "queries.jsonl"
            if query_path.exists():
                queries.extend(json.loads(line)["methods"] for line in query_path.read_text().splitlines())
            for mode, result in run["metrics"].items():
                print(f'| {name} | {run["extension"]} | {run["documents"]} | {run["queries"]} | {mode} | {cells(result)} |')
        else:
            print(f"| {name} | | | | 待完成 | | | |")
    if len(runs) == 6 and len(queries) == sum(run["queries"] for run in runs):
        print(f"\n六组 BEIR 汇总。nDCG@10 和 Recall@10 按数据集等权平均，P95 从 {len(queries)} 条查询的原始延迟计算。\n")
        print("| 方法 | nDCG@10 | Recall@10 | P95 ms |")
        print("|---|---:|---:|---:|")
        for method in ("vector", "bm25", "weighted_rrf", "routed"):
            result = {
                metric: mean(run["metrics"][method][metric] for run in runs)
                for metric in ("ndcg@10", "recall@10")
            }
            result["p95_ms"] = quantiles(
                [query[method]["latency_ms"] for query in queries], n=100, method="inclusive"
            )[94]
            print(f"| {method} | {cells(result)} |")
    print("\n## MIRACL 中文与标识符查询\n")
    print("| 规模 | 查询组 | 查询数 | 方法 | nDCG@10 | Recall@10 | P95 ms |")
    print("|---|---|---:|---|---:|---:|---:|")
    for name in ("routing-10k-dev-verified", "routing-100k-dev"):
        run = read(output / name / "summary.json")
        if not run:
            print(f"| {name} | 待完成 | | | | | |")
            continue
        for group in ("miracl_dev", "keywords", "mixed"):
            data = run["groups"][group]
            for mode, result in data["methods"].items():
                print(f'| {run["miracl_docs"]} | {group} | {data["queries"]} | {mode} | {cells(result)} |')
    print("\n## MIRACL 中文开发集全文检索对照\n")
    print("| 规模 | 版本 | 查询数 | 方法 | nDCG@10 | Recall@10 | P95 ms |")
    print("|---:|---|---:|---|---:|---:|---:|")
    for name in ("miracl-10k-dev", "miracl-100k-dev"):
        run = read(output / name / "summary.json")
        if not run:
            print(f"| {name} | | | 待完成 | | | |")
            continue
        for mode, result in run["metrics"].items():
            print(f'| {run["documents"]} | {run["extension"]} | {run["queries"]} | {mode} | {cells(result)} |')
    print("\n## 向量索引基线\n")
    print("| 数据集 | 向量 | 维度 | 查询 | 扩展 | ef_search | ANN Recall@10 | QPS | P95 ms |")
    print("|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for filename in ("sift-1m-local", "catalog-20k-local", "dbpedia-100k-local"):
        run = read(output / f"{filename}.json")
        if not run:
            print(f"| {filename} | | | | 待完成 | | | | |")
            continue
        for version, results in run["versions"].items():
            for ef, result in results["search"].items():
                print(f'| {run["dataset"]} | {run["documents"]} | {run["dimensions"]} | {run["queries"]} | {version} | {ef} | {result["recall@10"]:.4f} | {result["qps"]:.1f} | {result["p95_ms"]:.2f} |')


if __name__ == "__main__":
    main()
