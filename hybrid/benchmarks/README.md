# MIRACL 中文混合检索评测

在 VexDB-Lite PostgreSQL 1.3 上跑纯 BM25、纯向量、线性融合和 RRF。评测默认连接本机 `127.0.0.1:15433`，在独立的 `vexdb_miracl_10k` 或 `vexdb_miracl_100k` 数据库中导入语料。若本机已有项目的开发库，评测不使用其数据。

## 运行

首次用 Python 3.14 建立虚拟环境并安装依赖。模型首次从 Hugging Face 下载，缓存到 `.cache/`。已有该模型和虚拟环境时可直接运行第三条命令。

```bash
python3 -m venv benchmarks/.venv
benchmarks/.venv/bin/python -m pip install -r benchmarks/requirements.txt
benchmarks/.venv/bin/python benchmarks/evaluate.py \
    --subset 10k --split dev --output benchmarks/results/miracl-10k-next
```

连接密码默认读取工作区 `.vexdb-pg18.env`，也可以用环境变量 `PGPASSWORD`。每次选择一个新的输出目录。同一个语料、模型参数和分词版本会复用数据库导入及向量缓存。更换语料预处理参数时可用 `--database` 指定新的评测数据库。正式扩大规模前可加 `--split train` 调参，再使用 `--split dev` 报告结果。

## 口径

- 输入是本地 MIRACL 段落子集、查询和 qrels，保留原始文档 ID。指标将未标注结果按零相关处理。成绩是子集结果。
- 文档和查询采用同样的 Jieba 分词与 NFKC、大小写归一化。向量使用固定版本的 BGE-small-zh-v1.5 INT8 ONNX，取归一化 CLS 向量，最大 256 token。按模型用法为查询加检索指令。
- 默认 Top-10。融合两路各取 50 条，图索引 `ef_search=100`。评分使用四种实际 SQL 路径。计时完成后，在同一快照中比较两种融合的完整候选清单。
- 单连接复用，热身 20 条查询，轮换各方法的执行顺序。P50/P95 包含本机客户端的 SQL 往返和取回结果。embedding 离线生成。没有模拟并发负载。
- `summary.json` 保存指标、数据哈希与参数，`queries.jsonl` 保存逐查询结果和融合贡献，`vector-plan.txt` 保存向量执行计划。

## 加权 RRF 调参

在评测库已经导入 10k 语料后，分别收集训练集和开发集每路 50 条候选。训练阶段只用 train 标注，搜索关键词权重、关键词候选深度和 RRF 常数。冻结配置后，用 dev 比较纯向量、等权 RRF 和加权 RRF。

```bash
cd benchmarks
mkdir -p results/rrf-tuning
.venv/bin/python collect_candidates.py --split train --output results/rrf-tuning/train.jsonl
.venv/bin/python tune_rrf.py fit --candidates results/rrf-tuning/train.jsonl --output results/rrf-tuning/fit.json
.venv/bin/python collect_candidates.py --split dev --output results/rrf-tuning/dev.jsonl
.venv/bin/python tune_rrf.py check --candidates results/rrf-tuning/dev.jsonl --output results/rrf-tuning/dev-summary.json
.venv/bin/python verify_weighted.py --output results/rrf-tuning/live-dev
```

这些命令写入新输出文件，复跑可先另存已有结果。最后一步要求数据库扩展版本 1.4 或 1.5，用实际 SQL 核对加权排序，并按原评测口径记录延迟。开发集结果用于当前迭代比较，评估跨语料收益时应另留一份数据。

## 查询路由与关键词评测

评测需要已导入 10k 或 100k 语料，数据库使用 1.5 到 1.7。它将 MIRACL 中文开发集的 393 条查询与 24 条人工设计的错误码、型号、版本号查询混合。12 篇测试文档只在本次评测事务里可见，包含容易混淆的近邻型号或版本。测试标签来自受控样本，复杂生产查询仍需另外验证。可用 `--database` 指向已导入语料的独立数据库副本。

```bash
benchmarks/.venv/bin/python benchmarks/evaluate_routing.py \
  --output benchmarks/results/routing-next
```

单连接、预先生成 embedding，同一数据库快照内轮换纯向量、每次执行双路的加权 RRF、路由版。分别报告按查询组的 nDCG@10、Recall@10、MRR@10 和 P95。输出还记录普通查询排序是否改变、每条查询的路由、关键词分支执行计划。混合流量 P95 对关键词查询占比敏感。

## BEIR 两路候选与融合调参

`collect_beir_fusion.py` 读取已完成的 1.8 评测数据库，保存实际参加融合的两路候选和原始分数。将输出中的数据集 JSONL 传给 `replay_beir_fusion.py`，可计算候选并集召回、调参并检查留出查询。按查询 ID 哈希对半拆分，同一数据集的调参与评估使用不同查询。排序回放不计数据库延迟。`verify_beir_rrf_profile.py` 将报告中选出的 RRF 配置通过数据库 SQL 接口重测，并检查实际排名与回放一致。

NFCorpus 的留出样本可使用以下参数。它们来自该语料的调参结果，适用于显式调用。

```sql
SELECT doc_id, hybrid_score
FROM vexdb_hybrid.hybrid_search_weighted(
    $1::text[], $2::floatvector,
    text_weight => 0.65, top_k => 10,
    k_text => 50, k_vec => 50, rrf_k => 30
);
```

另用 `evaluate_fusion_gate.py` 对比固定调用预算下的向量分差和「分差加词频统计」路由。加 `--online nfcorpus trec-covid` 会用训练集锁定阈值，再测留出查询的实际触发率和 P95。在线原型把向量检索、词频查找和可选的融合请求都计入延迟。离线预算是按留出集排序选择固定条数，在线阈值独立逐条判断，因此实际触发率可能不同。

## 1.10 汇报验证

`standard_metrics.py` 使用线性增益计算 nDCG。`audit_metrics.py` 对已有排名调用 NIST trec_eval 交叉核对，并计算查询级配对 bootstrap 区间。`prepare_review.py` 创建隔离副本并保存1.9参考函数。`evaluate_bounded.py --version 1.10 --frozen-profiles ... --database-prefix vexdb_review110_ --compare-reference` 使用冻结配置比较新旧执行路径。`load_bounded.py` 测量1、4、8客户端闭环负载，默认每组1024次请求。`tests/concurrent_stats.py` 验证并发写入后的统计一致性。

历史结果中的 nDCG 使用过指数增益。跨版本汇报采用 `results/review110/standard-metrics.json` 中的官方线性增益复核，保留原始排名以便重新核对。

## SIFT-1M：单客户端和16客户端吞吐

`sift_concurrency.py` 专门测试已有原生向量图索引，使用完整100万条128维向量和1万条查询的精确L2 Top10真值。复用 `vexdb_bench_sift_18` 的物理副本，在独立的 `vexdb_bench_sift_111` 中升级本地SQL扩展至1.11。图构建参数为 `m=16, ef_construction=128`；测量 `ef_search=50/100/200`，1/16个客户端，每配置3轮。16个线程各持有独立连接，平分同一批1万条查询；不把各线程QPS相加，而使用总请求数除以并发墙钟时间。

```bash
cd /Users/rucinfo/Desktop/课程/vexdb
benchmarks/.venv/bin/python benchmarks/sift_concurrency.py \
  --output benchmarks/results/sift-concurrency-next --repeats 3
```

脚本读取已有数据库密码文件，需要连接本机Docker PostgreSQL，并调用 `docker info/stats/inspect` 和 `sysctl` 保存环境信息。与其他基准共用 `baselines/runner.lock`，已有测试占用时直接退出。应使用新输出目录。结果文件为 `summary.md/json`；`status.jsonl` 记录进度；逐查询返回ID、命中数及耗时保存在各轮 `.npz` 文件。连接、预热和指标计算不计时，SQL执行、客户端往返及取回10个ID计入耗时。

2026-11-29 后台运行的本轮结果可查看：

```bash
cat benchmarks/results/sift-concurrency-20261129/summary.md
tail -n 10 benchmarks/results/sift-concurrency-20261129/runner.log
```

SIFT Recall分母是精确近邻Top10的10个点，BEIR Recall分母是全部标注相关文档，二者不可直接比较。SIFT没有原始文本，不能衡量BM25或混合检索相关性。官方与本机的CPU架构、核心数、运行环境和客户端协议不同，报告并列参考值，不计算所谓同硬件加速比。

## 原始插件与本地扩展的同机对照

`sift_native_comparison.py` 使用上述相同计时代码，对照既有 `vexdb_bench_sift_12` 和 `vexdb_bench_sift_111`。前者是没有混合检索 schema 的原始1.2接口，后者加入本地1.11 SQL扩展。预检会核对原始容器与扩展容器的原生库SHA256、索引参数、数据量、ID及样本向量。两组在同一PG实例内串行交替运行，每个ef/并发配置按轮次反转组别先后顺序，避免把不同机器或不同时段的既有测试直接相除。

```bash
benchmarks/.venv/bin/python benchmarks/sift_native_comparison.py \
  --output benchmarks/results/sift-native-vs-extension-next
```

每种版本18组，共36万计时查询。结果自动写入输出目录的 `summary.md/json`；原始逐查询记录分放在 `original12/` 和 `ours111/`。2026-11-30后台任务目录为 `results/sift-native-vs-extension-20261130`。本实验用的是本机已安装的原始发行库，不是最新上游重编译或商业版全文索引。由于当前扩展没有修改原生向量库，这个实验验证纯向量回退情况；BM25融合开销和相关性应另用文本数据集评测。
