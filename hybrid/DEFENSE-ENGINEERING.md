# VexDB混合检索执行优化：答辩与维护者评审说明

项目贡献定位为：在保持原始排序契约的约束下，诊断PostgreSQL承载的VexDB混合检索成本，交付可选的计划复用接口，并验证适用边界。本项目没有修改VexDB原生图搜索内核，也不主张发明新的BM25、embedding、融合或计划缓存算法。

## 问题与固定约束

原始1.12 balanced先取ANN100，对前50候选补算BM25，再以固定0.3文本权重归一化融合。优化目标是降低相同质量下的执行开销。固定模型BGE128、候选、BM25公式、归一化、权重及同分规则；核对Top10 ID/顺序、分数、候选计数与BM25标记。Recall/nDCG保持原始混合水平，不能说成新方案提高了相关性。

吞吐是单/16客户端闭环总QPS，SQL内部并行关闭；分词和embedding推理不计入。因此没有在线embedding服务的端到端吞吐结论。

## 两条机制与失败证据

第一条路径按候选doc_id批量读取postings。覆盖索引让诊断查询从Index Scan变为Index Only Scan，Heap Fetches=0，但辅助索引从4.04MiB增到21.94MiB，约5.43倍。旧静态读优势在有界持续写入中没有充分保持：原始/批量同覆盖布局的P95仅改善约1.39%，P99略增。由此不全局加覆盖索引，也不将doc_batch作为默认。

第二条路径保持原始SQL评分逻辑，显式复用generic plan。对同一九参数RETURN QUERY SQL分别PREPARE，并用EXPLAIN ANALYZE比较custom/generic。NFCorpus与ArguAna各4条既有校准查询，每种模式预热后3个样本，共48个仪器化样本；逐查询输出与原始函数等价。

| 示例域 | custom平均规划ms | generic平均规划ms | custom平均执行ms | generic平均执行ms |
|---|---:|---:|---:|---:|
| NFCorpus | 0.5381 | 0.1030 | 2.8786 | 2.8859 |
| ArguAna | 0.6310 | 0.1336 | 6.2898 | 6.2942 |

该小样本支持“重复规划开销减少”的解释；它没有分离PLpgSQL外层和网络耗时。模式变化也可能改变物理计划。诊断保留脱敏节点结构、实际循环、缓冲命中/读取，不能据此证明所有工作负载执行计划相同，更不能把仪器化样本作为QPS测试或P95相加。

## 可调用交付物

0.3.0rc1新增hybrid_client.plan_cache模块及显式安装SQL。0.2.0rc1原wheel保留，支持升级及回滚。默认search不变。

```python
from hybrid_client.plan_cache import (
    install_plan_cache, uninstall_plan_cache,
    PlanCachePolicy, plan_cache_decision, search_with_plan_cache,
)
install_plan_cache(conn)

# ID绑定调用方自行校准的语料/索引版本、硬件、角色/RLS、并发和写入模式。
context = "my-revision:16-readers"
policy = PlanCachePolicy(frozenset({context}))
print(plan_cache_decision(policy=policy, context_id=context))
hits = search_with_plan_cache(conn, vector, tokens,
                              policy=policy, context_id=context)
uninstall_plan_cache(conn)
```

安装器只接受PG18/public-schema、未修改的1.12评分body、STABLE/invoker及原始函数配置。它只新增一个函数，generic设置限于该函数，不改变全局GUC；不建索引，不更换模型或原始函数。名称碰撞使事务回滚，卸载不使用CASCADE。

API默认没有批准上下文。未知/缺失上下文、category过滤和非默认预算/权重/scoring_path均只调用一次原始API，回退前不复制查询。批准上下文的SQL错误直接返回，缺少函数也不会隐式重试。context ID是调用方部署配置，不是实时并发探测、安全权限或自动数据集分类；调用方不应将它暴露为任意终端请求的优化开关。数据、索引、权限或负载变化后先撤销批准并重新校准。

## 验证与公平比较

核心速度基线是同一轮、同一索引、相同质量契约的原始混合API。原生ef64、纯embedding ef100和精确B-tree BM25用于质量/成本定位。自建BM25不是Lucene等成熟全文引擎的最佳实现；没有据此宣称行业领先。历史完整baseline与新优化分轮呈现，不拼接不同日期QPS计算加速比。独立业务盲测尚未提供，七个公开/开发域已多次观察。

实际安装wheel的参数/过滤/RLS测试包含owner预热后切换偶数/奇数受限角色，避免只验证owner。还验证安装冲突、未知契约拒绝、卸载后原始回退、错误透传、并发写入时RR快照分数一致，以及升级/降级删除新模块。原型730项跨Python CI证据与新交付包的本地/远端验证分开记录；新版本未跑完的CI不会标为通过。

旧原型只读实验通过11/14场景；NFCorpus单连接及Quora单/16并发存在门槛或尾延迟负例。旧证据继续保留。实际交付0.3wheel有自己的同轮复测报告，不自动继承原型收益，也不硬编码这些公开数据集名字作为生产批准清单。

## 可以与不可以主张什么

可以主张：交付保持原排序的可选执行路径；在声明的硬件、语料和并发上观察到条件性吞吐与延迟收益；提供安装/回退、权限和并发验证以及负例。

不能主张：新的检索算法或内核图搜索加速；Recall全面超过纯向量；所有业务普遍更快；最大吞吐由固定到达率写入测试得到；已通过生产SLO或修复原生向量fork模板复制问题。

答辩建议按“固定质量目标→基线成本→两条假设→控制实验与负例→可调用接口→部署批准与回退→限制”展开。对VexDB的工程价值是减少现有混合API的执行成本、提供维护者可审查的可选功能和可复现实证；评分仍取决于课程任务书。

实际交付包结果见[同轮复测](diagnostics/PUBLIC-API-03-RESULTS.md)，安装/回滚与权限证据见[0.3验证摘要](VALIDATION-0.3.0rc1.md)，机制汇总见[48样本摘要](diagnostics/PLAN-CACHE-MECHANISM.json)。
