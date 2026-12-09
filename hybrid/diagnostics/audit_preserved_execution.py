"""Aggregate the preselected equivalent execution plans without retuning."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'benchmarks'))
import numpy as np
from sift_concurrency import write_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);args=parser.parse_args();out=args.output
    state=json.loads((out/'summary.json').read_text());assert state['status']=='complete'
    result={};lines=['# 等价执行优化审计','',
        '参数固定ANN100/impact100、ef100、等权交叉RRF；优化只改变完整BM25的执行方式。校准先冻结执行路径，再核对全部留出查询候选池、分数、排名和Top10一致。',
        '三轮单/16客户端，每方法每轮512请求；排除分词/模型推理，含SQL、本机往返和ID映射。QPS=总请求/总wall，P95合并原始请求。','',
        '| 数据集 | 并发 | 校准选中路径 | 原QPS | 优化QPS | QPS倍数 | 原P95 ms | 优化P95 ms | P95变化 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for name,profile in state['profiles'].items():
        selected=profile['scoring_path'];result[name]={'selected_path':selected,'verified_queries':profile['verified_queries'],'performance':{}}
        for clients in (1,16):
            perf={}
            for path in ('original','point','batch'):
                runs=[r for r in state['runs'] if (r['dataset'],r['clients'],r['path'])==(name,clients,path)]
                assert len(runs)==3
                raw=[r for run in runs for r in json.loads((out/run['raw_file']).read_text())]
                assert len(raw)==1536
                assert set(r['qid'] for r in raw)==set(profile['evaluation_qids'])
                perf[path]={'qps':sum(r['requests'] for r in runs)/sum(r['wall_seconds'] for r in runs),
                    'p95_ms':float(np.percentile([r['latency_ms'] for r in raw],95)),
                    'qps_range':[min(r['qps'] for r in runs),max(r['qps'] for r in runs)]}
            old,new=perf['original'],perf[selected]
            ratio=new['qps']/old['qps'];latency=new['p95_ms']/old['p95_ms']-1
            result[name]['performance'][str(clients)]={'paths':perf,'selected_qps_ratio':ratio,'selected_p95_change':latency}
            lines.append(f'| {name} | {clients} | {selected} | {old["qps"]:.1f} | {new["qps"]:.1f} | {ratio:.2f} | {old["p95_ms"]:.2f} | {new["p95_ms"]:.2f} | {latency:+.1%} |')
    macro={str(clients):{'qps_ratio_geomean':float(np.exp(np.mean([np.log(r['performance'][str(clients)]['selected_qps_ratio']) for r in result.values()]))),
        'p95_ratio_geomean':float(np.exp(np.mean([np.log(1+r['performance'][str(clients)]['selected_p95_change']) for r in result.values()])))} for clients in (1,16)}
    lines+=['',f'逐查询等价核验：{sum(r["verified_queries"] for r in result.values())} 个留出查询，两种优化路径；另有校准查询核验和独立API/RLS验证。',
        '几何平均性能比（各域等权；不是合并吞吐）：','```json',json.dumps(macro,indent=2),'```',
        '此处“优化”对比同候选、同分数的旧交叉RRF，不能解释为已经超过纯向量或跨系统竞品。质量的绝对收益与损失见上一轮audited-summary.md。']
    write_json(out/'audited-results.json',{'datasets':result,'macro':macro});(out/'audited-summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'macro':macro,'datasets':{n:{'selected_path':r['selected_path'],'performance':{c:{k:v for k,v in p.items() if k!='paths'} for c,p in r['performance'].items()}} for n,r in result.items()}},ensure_ascii=False))


if __name__=='__main__':main()
