# SciFact倒排索引布局控制实验（2026-12-11）

只在自有临时库内替换辅助索引，同一语料、向量、ANN图和查询保持不变。实验结束删除整个临时库，未替换原始实验库索引或发布SDK。SciFact已被观察过，结果用于定位原因，不是新盲测。

## 对照设计

plain为上游默认(doc_id)索引；covering为(doc_id,term) INCLUDE(tf)。两种布局均保留相同主键(term,doc_id)，原始混合与新路径共享同一布局，避免把新索引只给优化方法。
布局顺序plain→covering→covering→plain→plain→covering；各布局3轮，每方法每轮512请求，1/16客户端，方法轮转；每阶段重建辅助索引并对postings执行VACUUM ANALYZE，使可见性状态可比。未对原生向量表执行VACUUM。
adaptive继续使用前一实验冻结规则，没有根据本实验拟合；doc_batch和original直接执行既有函数。PG18/Linux ARM64，ef100、jit关闭、内部并行关闭、enable_seqscan=off；外层force_generic_plan，函数内部force_custom_plan。所有方法计入SQL、往返和结果映射，不含分词/embedding。闭环QPS不是开放到达负载下的SLO。

## 排名质量

原始混合、doc_batch及adaptive在两种布局均验证300条查询的排名/分数等价；nDCG@10=0.75389，Recall@10=89.022%。辅助索引重建不改变语义质量。

## 同场性能

| 布局 | 并发 | 方法 | QPS | P50 ms | P95 ms | P99 ms | QPS变化 | P95变化 | 门槛 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| plain | 1 | original | 110.5 | 8.72 | 12.01 | 16.13 | +0.0% | +0.0% | 参考 |
| plain | 1 | doc_batch | 98.4 | 9.61 | 14.63 | 21.45 | -11.0% | +21.8% | 未通过 |
| plain | 1 | adaptive | 94.8 | 9.91 | 14.89 | 21.89 | -14.2% | +24.0% | 未通过 |
| plain | 16 | original | 579.2 | 21.84 | 46.68 | 67.43 | +0.0% | +0.0% | 参考 |
| plain | 16 | doc_batch | 536.4 | 24.18 | 54.40 | 85.65 | -7.4% | +16.5% | 未通过 |
| plain | 16 | adaptive | 581.3 | 22.81 | 44.71 | 86.06 | +0.4% | -4.2% | 未通过 |
| covering | 1 | original | 114.1 | 8.15 | 12.42 | 23.83 | +0.0% | +0.0% | 参考 |
| covering | 1 | doc_batch | 124.8 | 7.72 | 10.43 | 13.72 | +9.4% | -16.0% | 通过 |
| covering | 1 | adaptive | 116.1 | 8.50 | 12.04 | 13.59 | +1.8% | -3.0% | 未通过 |
| covering | 16 | original | 653.9 | 19.11 | 41.84 | 90.96 | +0.0% | +0.0% | 参考 |
| covering | 16 | doc_batch | 696.8 | 19.80 | 38.75 | 53.55 | +6.6% | -7.4% | 通过 |
| covering | 16 | adaptive | 689.6 | 18.90 | 36.80 | 51.41 | +5.5% | -12.1% | 通过 |

各轮QPS用于检查波动，不能只依据汇总门槛认定稳定收益：

| 布局 | 并发 | 方法 | 3轮QPS |
|---|---:|---|---|
| plain | 1 | original | 117.0, 119.0, 98.1 |
| plain | 1 | doc_batch | 78.6, 120.3, 105.6 |
| plain | 1 | adaptive | 79.2, 106.7, 103.6 |
| plain | 16 | original | 517.7, 667.2, 571.7 |
| plain | 16 | doc_batch | 401.8, 606.8, 686.8 |
| plain | 16 | adaptive | 508.0, 598.0, 657.7 |
| covering | 1 | original | 124.5, 127.7, 95.8 |
| covering | 1 | doc_batch | 122.8, 122.6, 129.1 |
| covering | 1 | adaptive | 142.5, 115.0, 98.8 |
| covering | 16 | original | 681.2, 673.7, 611.5 |
| covering | 16 | doc_batch | 610.5, 704.0, 802.0 |
| covering | 16 | adaptive | 679.9, 639.2, 760.5 |

每个布局内以共享该布局的original为参考；门槛为QPS+5%、P95−5%、P99不变差。跨布局变化同时影响原始方法，不能把covering下的新方法与plain下的原始方法直接混作纯执行优化收益。

## 索引代价与执行证据

| 布局 | postings堆 MiB | 辅助索引 MiB | 可见页/总页 |
|---|---:|---:|---:|
| plain | 30.45 | 4.04 | 3897/3897 |
| covering | 30.45 | 21.94 | 3897/3897 |

诊断对固定同一查询单独执行EXPLAIN (ANALYZE,BUFFERS)，不作为QPS样本；重点检查postings扫描节点、回表数及缓冲命中。完整计划保存在对应explain JSON。

| 布局/计划 | postings扫描类型 | 索引 | Heap Fetches | Shared Hit Blocks |
|---|---|---|---:|---:|
| plain-point | Index Scan | postings_pkey | 未报告 | 1760 |
| plain-doc_batch | Index Scan | postings_doc_id_idx | 未报告 | 240 |
| covering-point | Index Only Scan | postings_doc_id_idx | 0 | 1501 |
| covering-doc_batch | Index Only Scan | postings_doc_id_idx | 0 | 177 |

## 结论边界

覆盖索引属于新的物理前提：如果批量访问要依赖它，就必须同时说明存储成本、部署检测和失效回退，不能把现有旧库上的表现推广到默认新库。此前六域Impact实验库的辅助索引是(doc_id,term) INCLUDE(tf,impact_doc_len)，与上游默认布局不同。
本实验使用静态、VACUUM后的postings；持续写入会改变可见性并增加索引维护成本。本轮没有测量覆盖索引的写放大和长期P95，因此不能据此批准生产默认启用或稳定版。
访问规则跨域结果见[成本路由实验](ACCESS-COST-RESULTS-20261211.md)。完整原生VexDB/embedding/BM25历史基线见[统一对照](ACCESS-COST-RESULTS-20261211.md)，不把历史QPS拼接进本轮收益。
