# VexDB 图索引重试中的距离复用

**建议保留 RC2，内核实验默认关闭。** 参考图上，强制重试省下了 37.89% 的距离计算。七个数据集的候选 ID、顺序和浮点距离逐字节相同。[PostgreSQL 同索引实测](ANN-RETRY-PG.md)已完成，实际节省 35.45% 的计距。本文保留离线机制验证。

## 为什么保留原搜索宽度

原 VexDB 1.12 混合函数为排除自身先取 101 行。此前在六个开发集的 775 条校准查询中，581 条触发了 ef 100 → 200 的第二轮搜索。直接把初始 ef 改成 101，14 条查询的 Top10 顺序或成员变化，397 条查询的排序或融合分数变化。两次遍历可能访问相同节点，但第 101 行仍可能改变归一化范围。为此保留原遍历、排序、TID 展开和可见性检查，只复用同次扫描首轮算过的距离。

[此前数据库校准记录](RETRY-EVIDENCE.json)使用独立校准半集。[原有 RC2 报告](../VALIDATION-0.3.0rc2.md)中，16 客户端相对原始混合的七组 QPS 变化中位数为 +19.11%，P95 为 −17.39%。这两项属于 SQL 特化收益，不能与下表的离线降幅叠加。

## 七个数据集的离线对照

使用本地 BEIR 子集和预计算 BGE 向量，合计 97,490 篇文档、1,074 条唯一评测查询。前六个数据集沿用开发集哈希划分，SciFact 使用 300 条查询。存在按相关文档构造的子集，不能用作完整 BEIR 排行榜成绩。

FAISS 1.15.0 单线程构图，M=16、efConstruction=128。C++ 参考实现只在底层邻接表上执行最佳优先搜索，直接包含本次 PostgreSQL 的距离缓存头文件。单轮固定 ef=100，两轮强制执行 ef=100 和 200。每轮预热后，关闭、只计数、复用三种模式按相同查询顺序分别扫完整个集合，六轮覆盖所有模式排列。合计 38,664 次计时调用。时间计入本地函数调用及缓存分配释放，排除建图、融合、SQL、网络、锁、推理与排队。参考图遍历、向量运算和内存访问都与 PostgreSQL 有差异。

下表的毫秒数为两轮路径关闭 → 复用。最后一列为无重试的负对照。每组分位数由六轮样本合并计算，末行按数据集等权取相对变化中位数。TREC-COVID 只有 25 条唯一查询，尾延迟尤其不稳定。

| 数据集 | 查询数 | 两轮计距节省 | 两轮 P50 ms | 两轮 P95 ms | 两轮 P95 变化 | 单轮 P95 变化 |
|---|---:|---:|---:|---:|---:|---:|
| nfcorpus | 150 | 38.96% | 0.364 → 0.258 | 0.589 → 0.378 | -35.73% | -8.17% |
| quora | 150 | 36.65% | 1.156 → 0.911 | 1.762 → 1.392 | -21.02% | +29.04% |
| fiqa | 150 | 37.49% | 0.972 → 0.770 | 1.454 → 1.125 | -22.58% | -0.29% |
| scidocs | 150 | 37.80% | 0.901 → 0.730 | 1.656 → 1.332 | -19.55% | +1.78% |
| arguana | 149 | 37.12% | 0.637 → 0.524 | 1.095 → 0.880 | -19.64% | -4.83% |
| trec-covid | 25 | 37.00% | 0.801 → 0.649 | 1.311 → 1.075 | -18.01% | +1.29% |
| scifact | 300 | 39.01% | 0.536 → 0.428 | 0.919 → 0.769 | -16.27% | -16.55% |
| 变化中位数 | — | — | — | — | -19.64% | -0.29% |

按唯一查询统计，共节省 1,249,226 / 3,297,403 次计距，重试轮命中 60.99%。两轮 P50、P95、P99 变化的中位数分别为 −20.15%、−19.64%、−21.70%。计距节省比例不能直接换算成 QPS。单轮没有节省计距，首轮仍有建表开销。

Quora 单轮首次测得 P95 增加 29.04%。保持图和参数不变，追加 18 轮，每种模式独立执行 2,700 次单轮和 2,700 次两轮搜索。单轮 P95 为 0.790 → 0.798 ms（+1.02%），两轮为 2.016 → 1.504 ms（-25.38%）。无法据此保证无重试时的尾延迟。

## 离线检索质量

各格按 Recall@10 / nDCG@10 排列。BM25 在全部样本文档上检索，纯向量取首轮近邻，混合取首轮 100 条加重试首条未返回候选，排除自身后重排保留 100 条，前 50 条计算 BM25，文本权重 0.3。基于三种模式完全相同的逐轮候选和距离，仅对同一份结果计算一次质量。这里的相同限于同图的不同开关，不能用于断言新旧数据库索引相同。

| 数据集 | 纯 BM25 | 纯向量 | 混合（关闭、计数、复用共用） |
|---|---:|---:|---:|
| nfcorpus | 16.849% / 0.33286 | 20.008% / 0.38348 | 21.031% / 0.39794 |
| quora | 98.462% / 0.97813 | 99.795% / 0.99206 | 99.795% / 0.99394 |
| fiqa | 38.676% / 0.32816 | 56.451% / 0.49312 | 59.313% / 0.51005 |
| scidocs | 17.589% / 0.16364 | 25.000% / 0.24408 | 25.967% / 0.25092 |
| arguana | 67.114% / 0.41884 | 82.550% / 0.56383 | 81.879% / 0.59017 |
| trec-covid | 2.232% / 0.73174 | 2.660% / 0.86701 | 2.701% / 0.88973 |
| scifact | 81.150% / 0.68777 | 86.372% / 0.72176 | 89.022% / 0.75389 |

混合在七组 nDCG@10 上都高于纯向量。ArguAna 的 Recall@10 从 82.550% 降到 81.879%，Quora 持平。距离复用没有引入新的召回通道，也没有修复原来融合排序的取舍。

## 实现与上线限制

- [缓存](../../vexdb_pg/include/graph_index/retry_distances.h)按节点 ID 直接映射，命中前比较完整标签。首轮写入，后续仅读取，冲突重新计算。每次扫描最多 32,768 槽、256 KiB 槽空间，16 个同时活跃扫描最多占 4 MiB 槽空间。重扫清空，不跨请求共享。
- [扫描入口](../../vexdb_pg/src/graph_index/graph_index_scan.cpp)仅在显式只读事务且调用方已持有堆表 SHARE 锁时启用。常规只读快照不足以避免清理后的节点 ID 复用。排除临时表、异步写入、聚类、量化、非 U32、非 float 以及签名补召回。缺条件时走原路径。SHARE 锁会阻塞写入和常规 VACUUM，当前只适合静态实验库。
- 默认 `vexdb.retry_distances=off`。只观察用 `observe`，实际复用用 `reuse`。通过 `vexdb_last_search_info()` 查看首轮、重试、命中、复用及槽位字节数。关闭时未计数的零值不代表没有计算。
- 原生实验核对了全部返回字段和锁条件缺失时的回退。16 客户端长测仅四个数据集合并达标，写入影响和进程实际内存仍需评估。

## 复现

从仓库根目录执行。离线实验需已有 BEIR 样本和 BGE 缓存，路径见 [数据加载器](retry_fixture.py) 和 [原评测脚本](optimize_hybrid.py)。依赖项目评测环境、NumPy、psycopg 和 faiss-cpu。输入向量、数据库和模型未随代码分发。[结果 JSON](RETRY-EVIDENCE.json)含历史校准、六轮主实验、Quora 复测、图摘要和三种模式的分位数。

```sh
c++ -std=c++17 -O2 -I vexdb_pg/include vexdb_pg/test/retry_distances_test.cpp -o /tmp/retry-test
/tmp/retry-test
c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -I vexdb_pg/include hybrid/diagnostics/retry_replay.cpp -o /tmp/replay.so
python hybrid/diagnostics/retry_replay.py /tmp/replay.so /tmp/retry-main
python hybrid/diagnostics/retry_replay.py /tmp/replay.so /tmp/retry-quora --datasets quora --repeats 18
```

数据库复现条件如下。仅对安装了实验内核的独立本机 PG18 集群运行，设置 RETRY_PORT 和 PostgreSQL 认证。建库脚本只创建全新 retry_ 前缀数据库，已有同名库时停止。性能测试共用新索引，先逐条校验，再对每个连接预热 32 次，每轮固定 320 个请求。默认比较 RC2 三种开关，添加 --baselines 后同时对照原生向量 ef64、纯向量 ef100、全局 BM25、原始混合和 RC1。主实验轮换三个起始位置，追加对照交替执行四轮。所有方案同样持锁，计时不包含获取锁的等待。

```sh
python hybrid/diagnostics/retry_fixture.py
python hybrid/diagnostics/retry_trial.py /tmp/retry-pg --baselines --clients 1 16 --repeats 3
python hybrid/diagnostics/retry_trial.py /tmp/retry-long --followup /tmp/retry-pg --clients 16 --requests 4096 --repeats 4
python hybrid/diagnostics/retry_trial.py /tmp/retry-single --followup /tmp/retry-pg --datasets scifact --clients 1 --requests 2048 --repeats 4
python hybrid/diagnostics/retry_rescan.py
for dir in /tmp/retry-pg /tmp/retry-long /tmp/retry-single; do python hybrid/diagnostics/report_retry.py "$dir"; done
```
