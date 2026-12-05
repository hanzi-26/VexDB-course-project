# ANN预算与小窗口融合优化

实验目标是保持 nDCG@10 和 Recall@10，同时减少原生图搜索和BM25补分的总成本。正式1.12默认配置不变。

实现位于 `hybrid_client/budget.py` 与 `hybrid_client/sql/budget.sql`：在专用连接初始化时设置 `vexdb.ef_search`，每个请求只执行一次SQL，返回Top10 ID。搜索窗口候选全部补分；不同于过去在ANN100里补20/50条，本轮同时减少ANN探索和窗口大小。评分支持窗口min-max融合及原始余弦与饱和BM25融合。两种评分目标不同，不宣称排名等价；不增加独立关键词候选。

代码不增加模型、索引或原生动态库，也不修改现有表。查询词必须采用已有语料的tokenizer，向量采用固定BGE128。预算API是实验接口，不支持业务过滤；此类调用使用已有正式search API。连接设置属于会话，事务池或共享连接必须明确恢复，不能直接混用不同ef。

## 评测协议

1. 六个现有BEIR固定子集：NFCorpus、ArguAna、FiQA、SCIDOCS、TREC-COVID、Quora；另列Quora100k。既有子集保留已知正例，因此不等于完整BEIR成绩。
2. 每个数据集按qid哈希排序交替分成校准和评估两半；Quora两种规模沿用相同qid分组。本项目过去使用过这些公开集，不能将本轮留出包装成全新盲测。
3. 只在校准半集比较39组固定配置。原生ef=20/40/64/100；混合ef/窗口=(20,20)、(40,20)、(40,40)、(64,40)、(64,60)、(100,60)、(100,100)，每组五个固定评分配置。
4. 校准质量两指标必须不低于native100和native64；按实测校准中位延迟选配置，并要求比native100至少低5%，否则回退native100。原生也经过相同预算校准，提供更强对照。
5. 全部配置在开始任何评估集跑分前冻结，保存query、corpus ID与配置SHA256。评估结果不参与选参，失败不重选。
6. 同轮比较native100、native64、native_calibrated、current112和budget_selected；全部只返回10个ID。每方法1/16并发、3轮，每轮至少2048请求，完整查询循环等权，预热64，轮换执行顺序。合计210组。
7. 原生与新预算SQL采用相同generic plan；current112保留其正式函数内部custom plan。计时含SQL、传输和结果处理，不含embedding、分词、连接建立和预热。原生执行计划检查必须命中图索引。
8. 所有数据集保留原始请求延迟、query索引、逐查询排名。睡眠/系统时钟异常使测量失败，不当作高性能样本。
9. 对完成三轮的数据判定：两项质量观测不降，QPS至少+5%，P95至少-5%；另做逐查询配对bootstrap。六领域使用宏平均质量和性能比几何平均，100k单列，禁止直接平均不同规模QPS。
10. 选中纯向量的场景明确标注，不能把其收益归于BM25。未达标场景原样保留，不自动更新正式配置。

## 运行与产物

独立计算参考检查：

```bash
benchmarks/.venv/bin/python tests/budget_api.py
```

完整评测（需要本机Docker中的既有专用实验数据库）：

```bash
benchmarks/.venv/bin/python diagnostics/budget_trial.py \
  --output diagnostics/results/budget-trial-20261203
```

评测采用共享runner锁，防止多个本项目跑分任务并发污染。结果目录包括：`summary.json`、`summary.md`、`frozen-profiles.json`、各集`calibration.json`、每轮NPZ延迟与JSONL排名、最终`paired-quality.json`。数据库和索引大小保存在inventory中，不把数据库大小当作插件代码大小。

SIFT没有文本，只能作为纯向量回归对照。MIRACL中文需要中文模型的独立协议，不能与本轮英文BGE128混测。该协议属于本机检索性能评测，不替代生产SLO、开放到达负载、长时间读写和跨平台准入测试。

补充队列 `budget_extra_tracks.py` 在英文任务释放runner锁后继续运行：MIRACL10k/100k沿用已有中文BGE512维缓存、同样的校准/留出和五方法三轮协议，共60组；SIFT1M、DBpedia100k、Catalog20k则以原生1.2与1.12纯向量回退路径对照，共36组，全部固定ef=100、1/16并发、3轮，每轮完整查询循环至少2048请求。向量组nDCG记不适用，Recall使用精确近邻真值。总队列306组；补充结果目录的 `all-datasets.md` / `all-datasets.json` 自动合并全部轨道。各语料副本升级，不修改原始基线数据库。
