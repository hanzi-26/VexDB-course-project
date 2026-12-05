# VexDB-Lite PostgreSQL 混合检索

本地开发容器是 `vexdb-hybrid-pg18`。从 Mac 连接使用 `127.0.0.1:15433`，数据库为 `vexdb`，用户为 `postgres`，密码取自 `.vexdb-pg18.env`。数据保存在独立的 Docker 卷 `vexdb_hybrid_pg18_data`。

## 默认英文Embedding配置：BGE128

英文语料和后续BEIR评测统一使用`embedding-profile.json`中的`BAAI/bge-base-en-v1.5`固定revision：输入上限128 tokens、输出768维、CLS池化和L2归一化。BGE128是本项目配置名，128指token上限。查询使用官方检索instruction，文档不加instruction。

模型推理在应用端运行，插件继续接收向量；权重不打包进PostgreSQL扩展。英文客户端入口：

```python
from hybrid_client import BGEEncoder
encoder = BGEEncoder()
document_vectors = encoder.encode_documents(["Paris is the capital of France."])
query_vector = encoder.encode_queries(["What is the capital of France?"])[0]
```

使用`hybrid-benchmark/.venv/bin/python`运行，模型已下载到配置指定的本地缓存。新语料用`init_corpus(768)`；原MiniLM384维语料需要在新库重编码、重建向量索引，不能直接混用768维查询。本次仅固定默认模型和客户端，已有实验库不覆盖。此模型配置适用于英文，MIRACL中文历史评测继续单独保留。

当前应用端默认使用BGE128＋归一化分数融合，文本权重0.3、向量权重0.7，配置见`retrieval-profile.json`，实现见`hybrid_client/fusion.py`。原RRF保留为基线。重排仅作为诊断对照。NFCorpus上现有MS MARCO重排器降低了BGE混合排序质量，因此不默认启用。其余数据集用于继续验证泛化效果，不宣称已证明通用最优。

## 首次查询

```sh
docker exec -it vexdb-hybrid-pg18 psql -U postgres -d vexdb
```

连接后可以把下面的示例作为一个事务运行。末尾的 ROLLBACK 会清理演示数据。开始导入自己的语料时，单独执行一次 `init_corpus`，参数填写 embedding 模型的实际输出维度。

```sql
BEGIN;
SELECT vexdb_hybrid.init_corpus(3);

INSERT INTO vexdb_hybrid.docs (doc_id, content, tokens, embedding, category) VALUES
    (1, 'ORA-00942 权限排查', ARRAY['ora-00942', '权限'], '[0.8,0.2,0]', 'db'),
    (2, 'ORA-00942 错误码', ARRAY['ora-00942', '错误码'], '[0,1,0]', 'db'),
    (3, '对象可见性', ARRAY['对象', '可见性'], '[1,0,0]', 'db');

SELECT * FROM vexdb_hybrid.hybrid_search(
    ARRAY['ora-00942'], '[1,0,0]', 3, 2, 2, 'rrf', 'db'
);
ROLLBACK;
```

应用应使用同一分词规则处理文档和查询，保留文档中的重复词，以记录词频。正文变更时一起写入同一版本的词项和向量。文档与查询使用同一个 embedding 模型，部署时为每个语料固定维度。写入文档表会同步维护倒排表。BM25 的 IDF 和平均文档长度以全语料计算，类别条件限制候选。RRF 使用常数 60。线性融合采用文本 0.6、向量 0.4，单候选或同分的 BM25 路贡献为 0，和官方示例一致。

## 本机安装和升级

从包含 Dockerfile 的目录执行。已有基础镜像时可直接构建第二条。

```sh
docker build --platform linux/arm64 -f Dockerfile.vexdb -t vexdb-lite-course:pg18 .
docker build -f Dockerfile.hybrid -t vexdb-lite-course:hybrid .
```

首次建库由镜像初始化扩展。若已有数据库安装了扩展 1.2，应先使用包含新 SQL 文件的镜像启动，再对相应数据库执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.3'`。这是项目的本地扩展版本。混合检索由升级 SQL 交付，图索引继续使用上游发布包中的动态库。

## 迭代与验收

- 当前迭代交付 BM25、RRF、线性融合、独立候选数、类别过滤及逐路得分。核心实现位于 `VexDB-Lite/vexdb_pg/sql/vexdb_lite--1.2--1.3.sql`。
- 每次改动先跑 `bash hybrid-validation/run.sh`。脚本在开发容器建立临时数据库，验证新装、升级、索引路径、手算评分与回滚，结束时清理临时数据库。
- 下一迭代用 `benchmarks/` 的 MIRACL 中文子集建立四路评测，记录 nDCG@10 和 P95。拿到固定预算基线后，再测按需扩张搜索预算。

## 加权 RRF 开发版 1.4

`hybrid_search_weighted` 把 BM25 和向量的倒数名次贡献分别乘以 `text_weight` 和 `1 - text_weight`。两路缺失时该路贡献为零。`rrf_k` 控制名次下降时的分数衰减速度。原有 `hybrid_search` 继续提供等权 RRF 和线性融合。

下面是 MIRACL 中文训练集上选出的配置，查询向量由调用方绑定。

```sql
SELECT * FROM vexdb_hybrid.hybrid_search_weighted(
    ARRAY['ora-00942', '权限'], $1::floatvector,
    text_weight => 0.20, top_k => 10,
    k_text => 50, k_vec => 50, rrf_k => 10
);
```

已有 1.3 数据库使用含新升级脚本的镜像启动后，可执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.4'`。建议按查询场景选择是否调用加权融合。当前 MIRACL 子集上的质量与延迟对比见评测目录。

## 查询路由 1.5

`vexdb_hybrid.routed_search` 接收原始查询、分词结果和查询向量。普通文本只执行向量检索。对于识别出的错误码、型号或版本号，先通过正文上的 GIN 表达式索引找到包含相同标识符的文档，仅对这些文档计算 BM25，再与向量候选做加权 RRF。两路各取至少 20 条，关键词权重为 0.65，向量权重为 0.35，RRF 常数为 10。类别条件在两路生效。

```sql
SELECT * FROM vexdb_hybrid.routed_search(
    'ORA-00942 怎么排查？',
    ARRAY['ora', '00942', '排查'],
    $1::floatvector,
    top_k => 10
);
```

结果的 `route` 分别为 `vector`、`identifier_hybrid` 或 `vector_no_identifier_match`。最后一种表示识别到了标识符，但当前类别内无精确匹配，因此回落到向量检索。版本识别支持带 v 的点分版本、三段点分版本和带产品上下文的两段版本。规则覆盖常见技术标识符，可随实际业务扩充。

升级到 1.5 时会为已有语料创建标识符 GIN 索引，创建过程需要表锁，大语料安排在维护窗口。新执行 `init_corpus` 时自动建索引。已有文档分词和向量可以复用，正文的插入和更新由 PostgreSQL 维护表达式索引。

## 标识符 BM25 性能修复 1.6

1.6 在对候选文档打分前，先按查询词计算并物化文档频次和 IDF。已有 1.5 数据库启动包含升级脚本的镜像后，执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.6'` 即可，语料和索引直接复用。

## 按语料命中率路由 1.7

识别出标识符后，命中量探测优先使用现有 GIN 表达式索引。命中超过 256 篇，或在当前类别或全语料中命中至少 32 篇且占比超过 5% 的标识符，跳过 BM25。每个标识符最多向探测函数贡献 257 条匹配记录。多个标识符同时出现时，BM25 候选由通过检查的标识符决定。只有过宽的标识符命中时，`routed_search` 走纯向量，返回 `vector_common_identifier`。

32 篇、5% 和 256 篇是当前版本的初始策略参数。已有 1.6 数据库使用包含升级脚本的镜像后，执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.7'`，可复用现有语料和索引。

## BM25 统计维护 1.8

1.8 在写入语料时维护文档总数、总词数和每个词的文档频次。插入、更新和删除按 SQL 语句汇总变化，并与文档和倒排记录在同一事务中提交。普通 BM25 和标识符 BM25 查询均直接读取这些统计。语料通过 `vexdb_hybrid.docs` 写入，倒排表和统计表由扩展维护。

已有 1.7 数据库使用包含升级脚本的镜像后，执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.8'`。升级会锁住语料写入并扫描现有文档和倒排表回填统计，可继续使用现有向量和倒排索引。

## 有预算的两阶段检索 1.9

使用 `bounded_search` 先取向量候选，再从低频词的完整倒排列表补充候选。只有累计文档频次不超过预算的词才参与文本补召回，候选不会按文档 ID 截断。候选并集内对全部查询词按全局 BM25 统计精确打分，随后选择加权 RRF 或归一化线性融合。

默认向量窗口为 100，倒排补召回预算为 128。关闭补召回可将预算设为 0，得到窗口内重排。预算控制候选生成的倒排条数，评分仍与查询词数和候选数相关，墙钟延迟还受并发、缓存、类别过滤和向量索引遍历影响。全库 BM25 的 Top-K 仍需完整基线验证，候选截取可能损失相关文档。

```sql
SELECT * FROM vexdb_hybrid.bounded_search(
    $1::text[], $2::floatvector,
    top_k => 10, vector_candidates => 100,
    posting_budget => 128, text_weight => 0.2, fusion => 'rrf'
);
```

使用包含升级脚本的镜像后，执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.9'`。本次增加 SQL 函数，复用 1.8 的统计表、B-tree 和向量图索引。评测脚本保存在 `hybrid-benchmark/evaluate_bounded.py`，固定配置与校准配置使用同一半数留出查询比较。

本机 1.9 留出集校准选择了下列配置，结果见 `hybrid-benchmark/results/bounded19-final/summary.md`。

| 语料 | 向量窗口 | 补召回预算 | 文本权重 | 融合 |
|---|---:|---:|---:|---|
| NFCorpus | 100 | 128 | 0.65 | linear |
| Quora | 100 | 0 | 0.20 | linear |
| TREC-COVID | 100 | 128 | 0.50 | linear |

MIRACL 100k 中的窗口 RRF 提升了普通查询召回。受控错误码、型号和版本号样本则由现有 `routed_search` 得到更高的排序与召回，具体选择需要结合目标查询分布。

## 查询统计常量提取 1.10

1.10 将每个查询词的 IDF 和平均文档长度提前物化，候选内直接读取。升级 SQL 为 4619 字节，沿用原有二进制。可执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.10'`。

新版汇报统一使用 NIST trec_eval 的线性增益 nDCG，历史指数增益结果保留并标注口径。技术报告见 `VexDB-Lite-技术汇报-1.10.md`，官方工具复核、并发负载、统计一致性与实际执行计划位于 `hybrid-benchmark/results/review110`。性能实验使用冻结的1.9配置，保持每条查询的排名一致。

## 可选正排打分 1.11

1.11新增 `vexdb_hybrid.bounded_search_forward`，参数和返回列与 `bounded_search` 相同。它在候选文档现有tokens数组中统计TF，复用全局BM25统计，适合部分短文本或尾延迟敏感场景。长文档的解包、分组可能更慢，应按语料实测选择。升级执行 `ALTER EXTENSION vexdb_lite UPDATE TO '1.11'`。

三组留出集比较见 `hybrid-benchmark/results/forward111/summary.md`。本轮TREC-COVID的P95改善伴随中位延迟增加，NFCorpus继续采用定点探测。调研和论文适用范围见 `BM25混合检索-数据库与前沿论文调研.md`。
