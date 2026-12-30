# VexDB-Lite 自适应距离复用实测

固定混合检索的 ANN 候选、BM25 补分窗口与融合规则。索引重试时复用同一扫描首轮已经计算过的节点距离。自适应模式根据候选预算决定是否分配距离缓存，普通 Top10 在无预算提示时沿用原有计距路径。

## 结果

环境为 PostgreSQL 18.7 / Linux ARM64。下表为 16 客户端六轮、同一 RC2 路径自适应复用相对关闭复用的变化。QPS 取总吞吐，延迟分位数合并六轮计算。模型推理、建连、取锁等待不计时。

| 数据集 | QPS（关闭 → 自适应） | QPS 变化 | P95 变化 | P99 变化 | Recall@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| nfcorpus | 2019.0 → 2136.7 | +5.83% | -8.10% | -16.97% | 21.044% | 0.39766 |
| quora | 917.3 → 1111.6 | +21.18% | -17.11% | -30.42% | 99.795% | 0.99394 |
| fiqa | 889.5 → 1055.3 | +18.64% | -15.23% | -23.30% | 59.047% | 0.50805 |
| scidocs | 1040.5 → 1190.9 | +14.46% | -11.83% | -17.60% | 25.967% | 0.25092 |
| arguana | 920.4 → 968.5 | +5.22% | -7.28% | -4.17% | 81.879% | 0.59017 |
| trec-covid | 1337.3 → 1318.7 | -1.39% | +0.37% | +1.47% | 2.701% | 0.88981 |
| scifact | 1064.4 → 1219.5 | +14.56% | -11.96% | -11.93% | 89.022% | 0.75389 |

七库变化中位数为 QPS **+14.46%**、P95 **-11.83%**、P99 **-16.97%**。1,074 条混合查询的完整返回字段一致，实际计距减少 **35.45%**。TREC-COVID 仅 2/25 条查询触发重试，仍有轻微回退。

SIFT-1M 普通 Top10 三档共抽查 768 条，均未分配复用缓存。取 101 行的重试负载中，QPS +7.67%，P95 -13.67%，Recall@10 为 98.660%，结果一致。整组六轮实验共 978,048 次计时请求。

同一评测语料下，七库等权宏平均质量如下。双路基线是 VexDB 文档算法的单字段复现。

| 方法 | Recall@10 | nDCG@10 |
|---|---:|---:|
| 纯 BM25 | 46.010% | 0.52016 |
| 纯向量 ef100 | 53.225% | 0.60918 |
| 线性融合 | 52.837% | 0.57860 |
| RRF | 53.655% | 0.59934 |
| 窗口混合 | 54.208% | 0.62635 |

纯向量吞吐仍最高。窗口混合用候选内 BM25 补分提高 nDCG，在 ArguAna 上的 Recall 低于双路 RRF。绝对延迟和逐轮数据见 [自适应指标](diagnostics/ADAPTIVE-RETRY.json)、[基线与消融](diagnostics/ANN-RETRY-PG.md) 和 [双路算法与 SIFT-1M](diagnostics/OFFICIAL-COMPARE.md)。

## 复现环境与输入

从仓库根目录运行。需要 PG18 服务端和开发头文件、C++17、CMake 及 Boost。使用独立实例安装实验扩展，确认当前 postgres 进程已载入编译生成的版本。

```bash
cmake -S vexdb_pg -B build/pg -DCMAKE_BUILD_TYPE=Release
cmake --build build/pg -j 4
cmake --install build/pg
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./hybrid numpy h5py nltk jieba tokenizers
export PYTHONPATH="$PWD/hybrid:$PWD/hybrid/benchmarks:$PWD/hybrid/diagnostics"
D=hybrid/diagnostics
```

Python 3.11 或更新版本。将 [BEIR 压缩包](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/) 放在 `hybrid/benchmarks/beir/`，将 [SIFT-1M HDF5](https://ann-benchmarks.com/sift-128-euclidean.hdf5) 放在 `hybrid/benchmarks/sift-1m/`。具体文件名、向量缓存位置与 SHA-256 见 [输入清单](diagnostics/RETRY-INPUTS.json)。

- 有原实验工作区时，运行 `python "$D/prepare_retry_inputs.py" --link-workspace /path/to/vexdb-workspace`。脚本创建本地符号链接并验证所有哈希和形状。
- 新环境可重新编码。安装 `python -m pip install './hybrid[embedding]'`，获取 [固定版本 BGE-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a) 的本地快照，然后运行 `python "$D/prepare_retry_inputs.py" --encode /path/to/snapshot --allow-regenerated-vectors`。原向量用 Apple MPS 及 FP16 权重生成。重新编码和重新建图后，运行间排名与绝对性能可能变化，仍可验证本次运行中同索引各模式等价。
- 已按清单准备文件时，运行 `python "$D/prepare_retry_inputs.py"`。原始向量缓存、数据库、模型权重及逐请求日志在本地保留。

## 运行实验

设 `RETRY_PORT` 为本机专用 PG18 端口，使用 postgres 用户并通过 libpq 提供认证。首次运行应没有同名 `retry_*` 库。当前复用路径需要只读事务和表级 SHARE 锁，默认关闭。

```bash
python "$D/retry_fixture.py"
python "$D/official_sift_build.py"
python "$D/adaptive_install.py" enable
python "$D/adaptive_guard.py"
python "$D/retry_rescan.py"

OUT=hybrid/diagnostics/results/reproduction
python "$D/retry_trial.py" "$OUT/pg" --baselines --clients 1 16 --requests 320 --repeats 3
python "$D/retry_trial.py" "$OUT/pg-long" --followup "$OUT/pg" --clients 16 --requests 4096 --repeats 4
python "$D/report_retry.py" "$OUT/pg"
python "$D/report_retry.py" "$OUT/pg-long"

python "$D/official_compare.py" "$OUT/official" sift
python "$D/official_compare.py" "$OUT/official" beir
python "$D/official_compare.py" "$OUT/official/repeat" sift16
python "$D/official_audit.py" "$OUT/official"

python "$D/adaptive_trial.py" "$OUT/adaptive" sift hybrid
python "$D/adaptive_audit.py" "$OUT/adaptive" "$OUT/official/audit.json"
```

计时需要独占或负载稳定的实例。审计脚本重算 QPS、延迟分位数和质量指标，并核对各模式的查询调度、排序和结果字段。使用新编码向量时，最后一步以同一次复现生成的官方算法对照记录作为质量参照。
