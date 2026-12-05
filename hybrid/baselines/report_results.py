"""Render completed results and sizes; no database requests or benchmark execution."""
import argparse
from collections import defaultdict
import json
import os
import time
from pathlib import Path
import re
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
ORDER=['qdrant','pgtext','paradedb','milvus','weaviate','elasticsearch','vexdb']
LABEL={'pgtext':'pgvector＋pg_textsearch','paradedb':'ParadeDB','qdrant':'Qdrant','milvus':'Milvus（含依赖）',
       'weaviate':'Weaviate','elasticsearch':'Elasticsearch','vexdb':'VexDB1.11'}


def mem_bytes(value):
    m=re.match(r'([0-9.]+)\s*(B|KiB|MiB|GiB|TiB)',value)
    return float(m[1])*1024**['B','KiB','MiB','GiB','TiB'].index(m[2])


def render(out):
    objects=[json.loads(p.read_text()) for p in out.glob('*/*/summary.json')]
    images={}
    for obj in objects:
        images[obj['engine']]=' ＋ '.join(c['docker_cli_image']['Size'] for c in obj['resources_after']['containers'])
    lines=['# 统一 BM25＋Embedding 性能与体积对照','',
           '7个系统、6组固定BEIR子集；同一384维MiniLM缓存向量、同一Snowball分词、BM25(k1=1.2,b=0.75)、每路50候选、等权RRF(k=60)。',
           'nDCG使用trec_eval线性增益，Recall分母为所有正相关标注；每查询3轮、预热20条、单客户端、本机往返，排除模型推理。',
           'P95是两路串行调用加公共融合的客户端耗时。纯BM25/向量也取50候选评估前10。各家原生BM25与ANN实现存在差异，非各厂商官方最优成绩。',
           '',f'当前完成 **{len(objects)}/42组**。未完成的组不填估计值。','',
           '| 系统 | 数据集 | 混合nDCG@10 | 混合Recall@10 | 混合P95 ms | 向量nDCG@10 | 向量Recall@10 | 向量P95 ms |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    by_engine=defaultdict(list)
    for engine in ORDER:
        for obj in sorted((o for o in objects if o['engine']==engine),key=lambda x:x['dataset']):
            by_engine[engine].append(obj)
            h=obj['metrics']['hybrid_rrf'];v=obj['metrics']['vector']
            lines.append(f"| {LABEL[engine]} | {obj['dataset']} | {h['ndcg@10']:.4f} | {h['recall@10']:.2%} | {h['p95_ms']:.2f} | {v['ndcg@10']:.4f} | {v['recall@10']:.2%} | {v['p95_ms']:.2f} |")
    lines+=['','## 体积与内存','',
            '镜像为Docker CLI显示值，共享层可能重复计入；Milvus分列三个镜像。数据卷包含数据、索引、系统目录和WAL，不能当作纯索引大小。',
            '运行内存为预热前后两个样本的较大值；Milvus为三个容器合计，不是峰值内存。各数据集采用独立卷。','',
            '| 系统 | 数据集 | 镜像显示大小 | 入库后数据卷 MiB | 数据卷增量 MiB | 运行内存样本 MiB |',
            '|---|---|---|---:|---:|---:|']
    for engine in ORDER:
        for obj in by_engine[engine]:
            memory=max(sum(mem_bytes(c['memory_sample']) for c in obj[key]['containers']) for key in ('resources_warm','resources_after'))
            lines.append(f"| {LABEL[engine]} | {obj['dataset']} | {images[engine]} | {obj['resources_after']['data_volume_apparent_bytes']/2**20:.1f} | {obj['volume_increment_bytes']/2**20:.1f} | {memory/2**20:.1f} |")
    extensions=json.loads((HERE/'manifests/extension-files.json').read_text())
    lines+=['','## PostgreSQL插件文件','',
            '下表仅为实际.so文件体积，不含数据库、数据与SQL文件。不同发行包的符号剥离/编译方式不同，不能直接用于衡量代码复杂度。','',
            '| 部署 | 插件.so文件 | MiB |','|---|---|---:|']
    for name in ('vexdb','pgtext','paradedb'):
        for file,size in extensions[name].items():
            if file.endswith('.so'):lines.append(f'| {LABEL[name]} | {file} | {size/2**20:.2f} |')
    lines+=['','## 复现与范围','',
            '完整纯BM25、纯向量、统一混合与VexDB额外bounded111结果见summary.md；逐查询原始排名、TREC运行文件、官方trec_eval输出、镜像ID和原生索引元数据位于各组目录。',
            'NFCorpus/ArguAna为完整语料，其他数据集上限20000文档并保留相关文档；查询上限300。不是完整BEIR排行榜；也没有测并发QPS、冷缓存或写入性能。']
    (out/'overview.md').write_text('\n'.join(lines)+'\n')
    print(out/'overview.md')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'results/shared-rrf-v1')
    p.add_argument('--follow-pid',type=int)
    args=p.parse_args();previous=None
    while True:
        signature=tuple(sorted((str(f),f.stat().st_mtime_ns) for f in args.output.glob('*/*/summary.json')))
        if signature!=previous:
            render(args.output);previous=signature
        if not args.follow_pid:break
        try:os.kill(args.follow_pid,0)
        except ProcessLookupError:
            render(args.output);break
        time.sleep(10)
