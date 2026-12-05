# 当前默认：BGE128

用户已选定`embedding-profile.json`中的BGE-base-en-v1.5，128 tokens、768维。后续默认仅运行bge128；已完成NFCorpus、ArguAna的六方案对照保留在`results/diagnostic-v1`，其余四组在`results/diagnostic-bge128-v1`继续后台运行。

应用入口为`hybrid_client.BGEEncoder`，模型外置。诊断脚本可通过`--arms`显式重现历史对照；不同方案使用不同输出目录，不覆盖已完成的旧结果。当前NFCorpus重排未改善质量，重排不作为默认检索步骤。

下面记录原六方案对照设计和诊断方法。

# Embedding、截断、候选池与固定候选重排诊断

本目录独立于VexDB插件核心和跨数据库评测。原MiniLM缓存、已有数据库、已有结果均保留。新增模型放在本目录，不打包到插件，不在PostgreSQL进程中推理。

## 预先固定的实验

| 实验 | 向量维度 | 文档输入 | 查询输入 | 要回答的问题 |
|---|---:|---|---|---|
| minilm128 | 384 | 前128 tokens | 前128 tokens | 重新编码的精确检索对照 |
| minilm256 | 384 | 前256 tokens | 前128 tokens | 延长输入是否改善召回 |
| minilm512 | 384 | 前512 tokens | 前128 tokens | 进一步延长输入的收益 |
| minilm_chunk128 | 384 | 全文按126个内容tokens分块＋特殊tokens，重叠32；块分数取max聚合到原文档 | 前128 tokens | 截断与单向量表示是否丢失信息 |
| bge128 | 768 | 前128 tokens | 官方instruction＋查询，合计上限128 | 在相同长度上更换模型 |
| bge512 | 768 | 前512 tokens | 官方instruction＋查询，合计上限128 | 更强模型加长输入 |

MiniLM使用原冻结版本all-MiniLM-L6-v2，mean pooling＋L2归一化；BGE使用BAAI/bge-base-en-v1.5，CLS pooling＋L2归一化。BGE查询instruction为官方`Represent this sentence for searching relevant passages: `，文档不加instruction。所有未分块文档编码batch16；MPS可用时fp16权重、fp32池化，CPU为fp32。每个数据集记录实际设备、软件版本、模型revision、文件SHA256与大小。原MiniLM128缓存的文档向量与本次重编码做cosine一致性检查，记录batch96与batch16的数值差异。

固定参数，不根据测试标签挑模型或调融合权重。所有六组BEIR本地样本都运行，先NFCorpus。语料、qrels、seed与现有跨库轮次相同；除NFCorpus/ArguAna完整语料外，其他组是上限20000文档、保留相关文档的固定子集，不能作为完整BEIR排行榜成绩。

## 三层诊断

1. **候选召回**：独立精确BM25与精确cosine检索，保存两路Top100，分别计算Recall10/50/100；同时记录50＋50、100＋100并集召回，以及RRF后Top100召回。用精确计算排除ANN索引误差，文档级分块聚合不重复计数。
2. **输入信息**：MiniLM128/256/512固定同一模型、池化与精度；分块覆盖全文。记录各模型真实token长度的128/256/512截断比例、块数、向量缓存大小；不使用英文单词数冒充tokens。
3. **固定候选重排**：每个方案冻结其等权RRF(k60)、每路100候选得到的Top100文档，再用cross-encoder/ms-marco-MiniLM-L6-v2联合读取query-document。只重排这100条，保存pool hash并检查集合和Recall100不变。重复的query-document对共享打分缓存，不改变任何方案候选集合。

同时计算两路并集和固定Top100池的理想排序Oracle nDCG@10。**Oracle使用真实标注，只是事后诊断上限，不参与检索、模型输入、模型选择和可部署排序**。如果并集召回高但RRFTop100低，问题在融合截断；如果固定池Oracle高但实际nDCG低，排序仍有提升空间；若并集召回也低，重排无法补回漏检。

## 指标和耗时

每个方案报告纯向量、RRF50、RRF100、固定池重排的线性增益nDCG@10和Recall10/50/100，逐查询与NIST trec_eval核对。另报唯一查询配对bootstrap5000次的95%区间；不把请求重复次数视作独立样本，不在区间跨零时声称确定改进。这是多个预设对照的探索性分析，区间未校正多重比较。

精确向量计算、查询编码和重排推理分开计时，不能将NumPy检索P95冒充数据库P95。查询编码先预热5条，再测所有查询；重排效果覆盖全部查询，单请求100候选的真实延迟另在固定哈希选择的30条查询上测量，方案顺序轮换。共享打分缓存的并集总推理时间不用于冒充单个请求的P95。额外保存模型权重大小、向量文件大小和chunk owner映射大小。

## 后台队列与复现

```sh
# 在项目根目录启动一次；queue.lock防止重复启动
OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  benchmarks/.venv/bin/python diagnostics/launch.py

# 查看队列、数据集进展和结果
cat diagnostics/results/diagnostic-v1/queue-status.jsonl
cat diagnostics/results/diagnostic-v1/overview.md
tail -30 diagnostics/logs/queue.log

# 手动复现；应避开其他benchmark计时，不要与后台队列同时运行
benchmarks/.venv/bin/python diagnostics/run_diagnostics.py \
  --datasets nfcorpus --output diagnostics/results/manual-nfcorpus
```

队列等待现有跨数据库评测释放共享锁，修复后补跑未完成baseline组，再执行模型检查和六组诊断。重推理期间暂停已知旧BEIR评测，正常结束/SIGTERM自动恢复；不停止其他用户服务。权重下载独立进行，固定官方revision并校验官方LFS SHA256；当前网络使用hf-mirror.com传输相同文件，下载源写入lock文件。下载失败不会写ready标记。

缓存按独立实验目录保存；protocol或模型revision变化时要求新输出目录，避免误用旧向量和打分缓存。文档向量按批保存进度；候选池按方案保存；重排按查询保存打分缓存，任务中断后可继续。

- `protocol.json`：预先固定的设计。
- `models.lock.json`：模型revision、下载源、大小、SHA256。
- `models.py`：本地离线编码和重排。
- `retrieval.py`：精确BM25、cosine结果处理、RRF与Oracle。
- `run_diagnostics.py`：实验与报告；`run_queue.py`：串行后台调度。
- `validate.py`：独立数学/官方指标/模型接口检查，不属于插件核心。
- `results/diagnostic-v1/<dataset>/summary.md`：完整结果。

官方模型：[MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)、[BGE-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5)、[MS MARCO MiniLM reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)。参考实现与数据：[BEIR](https://github.com/beir-cellar/beir)、[NIST trec_eval](https://github.com/usnistgov/trec_eval)。实验设计参考本机[experimental-design SKILL.md](/Users/rucinfo/.codex/skills/experimental-design/SKILL.md)，模型接口工作使用[transformers SKILL.md](/Users/rucinfo/.codex/skills/transformers/SKILL.md)。

实验流程与模型接口参考：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)。该文是工具流程来源，不是检索性能证据。

运行修复记录：CPU单线程、延迟加载未使用的ONNX Runtime，避免混用OpenMP运行库；2026年11月25日本机MPS模型检查已通过。CPU重排路径曾产生非有限结果，本轮仅使用已验证的MPS路径，不将CPU回退视为已验收。
# 原生向量与实际混合检索吞吐对照

## 2026-12-03 论文启发的安全剪枝实验

入口 `paper_bound_trial.py`，结果 `results/paper-bound-20261203-v2/summary.md`，论文、固定参数和源码哈希在manifest.json。方法借鉴UniGraph（2026-11-16预印本，ICDE2027在审）的dense-first剪枝与EAHR（2026-08预印本）的固定目标/执行分离，不声称复现统一图、精确全列表或论文中的加速数字。

本地适配采用新的融合目标：`(1-alpha)*dense_minmax + alpha*BM25/(BM25+sum_IDF)`。BM25采用k1=1.2、b=0.75，每项贡献不超过2.2*IDF，所以词法归一化上界为11/16。向量前10的最小dense贡献是最终第10名分数的下界；候选dense贡献加词法上界低于该阈值时，跳过其BM25。保留边界候选并加入1e-12容差。保证仅限固定ANN100候选与这个新评分目标的Top10；不能把它称为与1.12评分等价。尾部未评分文档仅用于候选Recall@100，不承诺完整融合顺序。

先对七个语料的全部查询比较新目标的“全量评分/边界剪枝”Top10，再测原生、当前1.12、alpha0.1/0.3全量和剪枝六方案。每方法单/16并发、三轮，向量和模型固定，参数不按测试标注选择。原六个BEIR库只读克隆后升级1.12，原实验库不改。所有负结果保留；默认接口不自动切换。

数学边界回归：`tests/dense_bound_math.py`。真实数据库20条查询、两权重的初始检查Top10一致，平均45.05条BM25计算，范围12—100；这是相对全100补分的计算量，不是延迟收益或工业级通过证明。

## 1.12回退与补召回实验

`optimize113.py` 的当前结果在 `results/optimize113-20261203-v3`。这是实验分支名称，不代表已发行1.13。默认1.12接口未替换。

`hybrid_client.fast.search_fast` 为可选单SQL客户端路径。最初严格排名检查发现查询9776的ANN候选不同，失败记录保留于 `results/optimize113-20261203`。后续明确检查实际候选池内的评分正确性、公开候选集合/Top10差异并测量实际质量；不得把“固定池公式一致”表述成“完整返回排名等价”。未通过质量与性能验收前不提升为默认。

关键词补召回见 `sql/rare_expand.sql`：完整读取DF不超过32、累计DF预算64的低频词倒排，不按文档ID截断。向量100候选与新增关键词候选合并、补齐全局BM25和新增文档真实向量分数。权重0.1/0.3固定，不使用测试标注选择。100k Quora与原六个BEIR固定子集分开报告，同轮原生向量基线不变。预算是实验设置，不宣称通用最优或必然提高相关性。

## 工程测试缺口修复队列

入口 `readiness_gaps.py`，本轮结果为 `results/readiness-gapfill-20261202/summary.md`，源文件哈希、模型版本和未覆盖项在 `manifest.json`。先等待现有评测锁，不与主队列抢资源。

`readiness_load_v2.py` 与原长测代码分开，避免改变正在运行的测量。新工具检测墙钟与活动计时的偏移，休眠或明显时间调整会中止发送并标为无效；核算计划、提交、成功、SQL错误、拒绝及未发送请求；分别保存端到端、执行/传输、排队/调度延迟。P95/P99仅对成功请求计算，失败和拒绝另报。每组保存资源采样、原始延迟及校验结果。测试分固定速率、Poisson、突发到达，并补测10万篇语料的持续读取和并发写入。

生命周期验证只启动新的临时容器，限2CPU/2GiB，绑定本机15435端口，使用临时随机口令；不重启或停止已有容器。覆盖新装/升级回归、只读角色、事务回滚、正常重启、SIGKILL后已提交/未提交数据恢复，以及新装与旧版本升级两种情况下的pg_dump/pg_restore。500条3维夹具只验证正确性，不作为性能规模证据。测试容器结束时清理，失败日志与备份文件保留。

计时核算的实际问题回归可单独运行：

```bash
benchmarks/.venv/bin/python tests/test_load_accounting.py
```

没有业务SLO、真实百万篇英文混合语料、其他PG/CPU平台和独立业务留出集的项目，继续列为未覆盖，不会因长测完成自动改为“工业级合格”。

## 2026-12-02 工程准入后台队列

入口 `readiness_background.py`，本轮结果在 `results/readiness-20261202/`，启动前的只读及读写冒烟结果在 `results/readiness-smoke-write-20261202/`。使用共同评测锁，所有并发写入仅在专用数据库 `vexdb_admit_quora20k_20261202` 和 `vexdb_admit_quora100k_20261202` 内进行，不修改原实验库。不执行数据库重启、崩溃注入或默认配置替换。

执行顺序：

1. 精简原生基线：只返回ID、只绑定一次向量；先核对排名，再在六个原有BEIR固定子集上，与当前两SQL混合及单SQL补分100/50/20同轮测量1/16并发、三轮，输出QPS、P95/P99、nDCG、Recall。
2. `readiness_scale.py` 从原始Quora构建固定10万篇真实文本子集，BGE128固定模型，复用同ID缓存并验证模型一致性，其余向量分批编码并保存断点。创建独立语料库、统计和向量索引，并执行五方法质量/吞吐对照。模型进程退出后才开始负载测试。
3. 在20k和100k两个规模，对精简原生、当前混合、sql50、sql20分别测试100/500/1500 QPS的60秒开放到达负载。每次最多16执行线程、64在途请求；饱和拒绝纳入失败比例。成功请求的延迟从计划到达时刻计算，包含排队；失败/拒绝单独报告，不混入成功延迟分位数。
4. 各方法以200 QPS运行30分钟持续读取；随后以200 QPS读取加单写入者的插入/更新/删除循环运行120秒。记录写入提交循环数及错误，结束后全量核对文档数、总词数、全部DF统计。

汇总 `summary.md/json`；公平基线 `fair-summary.md`；扩大规模 `scale100k/quality-throughput.json`；每组负载原始延迟及错误记录在 `loads/`。长测每60秒在 `runner.log/status.jsonl` 输出进度。

百万篇英文文本的同口径语料及向量目前未准备，不复制文档扩充、不宣称已通过百万级混合检索验证。未定义业务SLO，因此队列输出测量证据，不自动授予“工业级合格”。

```bash
benchmarks/.venv/bin/python diagnostics/readiness_background.py \
  --output diagnostics/results/readiness-next
```

本轮优化脚本为 `optimize_hybrid.py`，后台结果目录为 `results/hybrid-sql-optimization-20261201`。先对六个数据集的固定30条查询拆分向量SQL、BM25 SQL、客户端准备和融合的耗时，保存 `profile.md`、原始分段记录和服务端EXPLAIN。随后逐查询验证合并SQL补分100条时与当前两SQL路径排名一致，补分20/50条时仍保留相同ANN100候选。通过后同轮比较 `native_vector`、`our_hybrid`、`sql100`、`sql50`、`sql20`，单/16并发各三轮，输出QPS、P95、nDCG@10、Recall@10/100。诊断计时不混入正式吞吐测量。

可复跑命令（使用新的输出目录）：

```bash
benchmarks/.venv/bin/python diagnostics/optimize_hybrid.py \
  --output diagnostics/results/hybrid-sql-optimization-next
```

合并SQL实现放在 `hybrid_client/window_sql.py` 和 `hybrid_client/sql/window_fused.sql`，不增加原生动态库或模型依赖。原默认路径不变，等待本轮质量和性能结果后再选择默认配置。20/50只缩小BM25补分范围，向量候选始终100；未补分候选的BM25为零，不是“精确BM25等价”优化。没有引入独立关键词召回。

`compare_hybrid_throughput.py` 对比 VexDB 原生向量 SQL 与本项目实际的 ANN100→BM25 补分→加权融合路径。使用既有六个 BEIR 固定子集和 BGE128 缓存，单并发/16并发，各三轮，每组至少2048次请求并按完整查询循环重复。两组均强制走原生向量索引，检查执行计划，计入客户端融合及SQL往返，排除embedding和分词。

```bash
benchmarks/.venv/bin/python diagnostics/compare_hybrid_throughput.py \
  --output diagnostics/results/native-vs-actual-hybrid-next
```

本次后台结果目录为 `results/native-vs-actual-hybrid-20261201-v2`，自动更新 `summary.md/json`。最初预检发现小语料使用顺序扫描，原始 `native-vs-actual-hybrid-20261201` 目录保存失败记录，不纳入结果。此前SIFT 1.2/1.11比较均未执行BM25，只是纯向量回归验证。本次混合仍限定向量100候选内补分，没有独立关键词候选扩展。
