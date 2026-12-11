# 访问成本与索引布局实验

本实验评估原始1.12 balanced混合检索的物理执行优化，不更改候选、评分或默认SDK。SciFact与六个开发域都已被观察过，不作为业务盲测。

## 成本路由

`access_cost_trial.py`在六域每域最多32条校准查询上测量原始API与四种服务端访问计划。记录已知词数、候选平均token长度、DF和语料平均长度；只用前两项及原始point/forward分支拟合两个阈值，不用相关性标签或数据集名称。候选阈值和退化惩罚固定在源码中。

生成的实验SQL直接复用同一语句中的词项和候选CTE，条件执行point/forward或doc_batch；没有额外客户端统计RPC。评估包含特征聚合、路由、SQL规划和客户端开销。所有新路径必须逐查询核对Top10 ID/顺序、分数、候选计数和BM25评估标志，计时阶段再次检查返回ID。

校准与压测外层会话均使用`force_generic_plan`，函数内部仍是原始契约的`force_custom_plan`。首轮v1的校准外层模式不一致，保留全部数据但不用于准入；v2重新校准、冻结并执行验证。不得修改输出目录中的旧结果来替代重跑。

## 索引布局控制

`index_layout_trial.py`在一个自有临时SciFact库中固定语料、缓存向量、ANN图和查询，切换辅助索引：

- 上游默认：`postings(doc_id)`。
- 最小覆盖布局：`postings(doc_id,term) INCLUDE(tf)`。

两种布局都保留相同主键`(term,doc_id)`，原始API和优化方法共享布局。布局顺序ABBAAB，每种3轮；方法轮换，单/16客户端，每方法每轮512请求。每阶段重建辅助索引并对postings执行VACUUM ANALYZE，不对向量表执行VACUUM。独立EXPLAIN诊断不计入QPS。

这项控制用于区分查询成本与索引前提，不自动安装生产索引。静态可见性下的读收益不能替代写放大、写入导致的可见性变化和长期尾延迟验证。

## 运行

从模块根目录执行，需要专用PG18/Linux ARM64实验环境、既有六域`vexdb_impact_*_20261203`语料库、BEIR公开数据及之前缓存的BGE128向量；SciFact缓存来自`release-artifacts/0.2.0rc1/scifact/`。数据、模型、逐请求结果与凭据不随源码分发。连接由`benchmarks/sift_concurrency.py`配置，真实密码禁止入库或日志。

```bash
python diagnostics/access_cost_trial.py --output diagnostics/results/<新目录> --stage calibrate
python diagnostics/access_cost_trial.py --output diagnostics/results/<同一目录> --stage evaluate
python diagnostics/report_access_cost.py diagnostics/results/<同一目录>

python diagnostics/index_layout_trial.py --output diagnostics/results/<另一个新目录> --policy-dir diagnostics/results/<成本路由目录>
python diagnostics/report_index_layout.py diagnostics/results/<索引布局目录>
```

实验安装函数前会校验名称冲突，不覆盖原始函数。六个专用既有库仅临时安装/移除实验函数，SciFact从template0新建并逻辑重建，finally删除自有数据库。不要使用存在原生向量fork复制限制的二进制模板复制来准备新库。运行使用共享排他runner锁，不能同时启动两个性能实验。

## 判定

QPS为闭环总吞吐，单条SQL内部并行关闭；P50/P95/P99来自逐请求数据。不含分词与embedding推理，不声称端到端模型服务吞吐。性能门槛同时要求QPS至少提高5%、P95至少降低5%、P99不变差；保留全部负例，不能以某一个数据集的收益批准通用路由。

SDK wheel、正式tag、默认配置和稳定版准入均不由本实验自动修改。原生VexDB、纯embedding、纯BM25的历史完整对照属于另一轮测量，不与本轮的QPS拼接为同场收益。
