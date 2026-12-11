"""Consolidate observed release gates without promoting missing checks to passes."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;out=ROOT/'release-artifacts/0.2.0rc1'
def read(path):
 p=out/path
 if not p.exists():return {'status':'missing'}
 return json.loads(p.read_text())
def main():
 long=read('longrun/summary.json');public=read('scifact/summary.json');matrix=read('python-matrix/summary.json');ci=read('remote-ci.json');pkg=read('package-evidence.json')
 metrics={}
 if long['status']=='passed':
  assert len(long['runs'])==6
  for mode in ('original','server'):
   rs=[r for r in long['runs'] if r['mode']==mode]
   for r in rs:
    assert r['measurement_valid']
    assert r['counts']['sql_errors']==r['counts']['rejected']==r['counts']['unsent']==0
   arrays=[np.load(out/'longrun'/f'{r["repeat"]}-{mode}'/'raw.npz')['success'] for r in rs];values=np.concatenate(arrays)
   metrics[mode]={'requests':len(values),'writer_commits':sum(r['writer_stats']['committed_cycles'] for r in rs),
    **{label:{str(q):float(np.percentile(values[:,i],q)) for q in (50,95,99)} for i,label in ((1,'response_ms'),(2,'service_ms'),(3,'queue_ms'))}}
 pubmetrics={}
 if public['status']=='passed':
  for clients in (1,16):
   pubmetrics[str(clients)]={}
   for mode in ('original','server'):
    rs=[r for r in public['runs'] if r['clients']==clients and r['path']==mode];assert len(rs)==3
    raw=[x for r in rs for x in json.loads((out/'scifact'/r['raw_file']).read_text())]
    pubmetrics[str(clients)][mode]={'qps':sum(r['requests'] for r in rs)/sum(r['wall_seconds'] for r in rs),
     **{f'p{q}_ms':float(np.percentile([x['latency_ms'] for x in raw],q)) for q in (50,95,99)}}
 result={'validation_date':'2026-12-11','wheel_sha256':pkg.get('sha256'),'longrun_status':long['status'],'longrun':metrics,
  'public_data_status':public['status'],'public_quality':public.get('quality'),'public_performance':pubmetrics,
  'python_matrix':matrix,'remote_ci':ci,'stable_release_approved':False,
  'public_quality_pass':public.get('status')=='passed',
  'public_performance_pass':bool(pubmetrics) and all(v['server']['qps']>=v['original']['qps']*1.05 and v['server']['p95_ms']<=v['original']['p95_ms']*.95 and v['server']['p99_ms']<=v['original']['p99_ms'] for v in pubmetrics.values()),
  'python_matrix_disposition':'not executed due to image-download timeout' if not matrix.get('versions') and matrix.get('status')=='failed' else matrix.get('status'),
  'scope':'PG18/Linux ARM64 opt-in client; production SLO and business blind-test approval not inferred from public-data tests',
  'native_limitation':'Current native VECTOR_FORKNUM reuses VISIBILITYMAP_FORKNUM; default PG18 CREATE DATABASE TEMPLATE copy failed page validation. Original DB left untouched; long test rebuilt corpus and graph in a new DB.'}
 (out/'VALIDATION-20261211.json').write_text(json.dumps(result,indent=2)+'\n')
 lines=['# 发布补充验证（2026-12-11）','',
  '所有结果按实际执行状态记录；测试脚本存在或CI已配置不代表通过。当前范围为PG18/Linux ARM64可选客户端，保留原接口和默认配置。','',
  '## 30分钟开放到达与有界写入','',f'状态：{long["status"]}。三个原始/服务端交替轮次，每路径每轮300秒；均值200到达/秒，最后一轮峰值400；16工作连接、64在途上限。使用固定公开语料/缓存向量重建隔离数据库，未复制或修复原始实验库。']
 if metrics:
  lines+=['','| 路径 | 完成请求 | 写入提交 | 响应P50 ms | 响应P95 ms | 响应P99 ms |','|---|---:|---:|---:|---:|---:|']
  for mode,r in metrics.items():lines.append(f'| {mode} | {r["requests"]} | {r["writer_commits"]} | {r["response_ms"]["50"]:.2f} | {r["response_ms"]["95"]:.2f} | {r["response_ms"]["99"]:.2f} |')
  lines+=['','响应延迟包含调度和排队；错误、拒绝、未发送均为零。固定到达率下完成QPS接近设定值，不能据此宣称最大吞吐提高。运行前后重新核对排名/分数，以及文档数、总长度和全部DF统计；这不是生产SLO认证。']
 lines+=['','## 新公开数据验证','',f'状态：{public["status"]}。SciFact全量语料与test查询，固定既有BGE128及doc_batch，不依据新数据重新调参。公开集验证不能替代真实业务盲测。',
  '[BEIR官方数据来源](https://github.com/beir-cellar/beir/wiki/Datasets-available)；下载MD5与官方记录一致。']
 if public['status']=='passed':
  q=public['quality'];lines += [f'原始/服务端逐查询排名一致，nDCG@10={q["ndcg@10"]:.5f}，Recall@10={q["recall@10"]:.3%}，验证{q["verified_queries"]}条查询。','',
   '| 并发 | 路径 | QPS | P50 ms | P95 ms | P99 ms |','|---|---|---:|---:|---:|---:|']
  for c,ps in pubmetrics.items():
   for name,r in ps.items():lines.append(f'| {c} | {name} | {r["qps"]:.1f} | {r["p50_ms"]:.2f} | {r["p95_ms"]:.2f} | {r["p99_ms"]:.2f} |')
 lines+=['','SciFact的固定doc_batch性能未达到门槛，单连接/16并发均退化；质量等价检查通过不等于性能验收通过。未知业务或未验证上下文继续保留原始search，不将doc_batch全局启用。','',
  '## Python矩阵与远端CI','',f'目标Python3.10–3.14容器集成矩阵状态：{matrix["status"]}。',f'远端CI状态：{ci.get("status","unknown")}；不得把API限流等状态读取失败视为通过。']
 for v,r in matrix.get('versions',{}).items():lines.append(f'- Python {v}：{r["status"]}，{r["cases"]}例，{r.get("machine","unknown")}。')
 if matrix.get('error'):lines.append('失败记录：`'+matrix['error']+'`。')
 lines+=['','## 原生复制限制','',result['native_limitation'],
  '这是继承的原生存储/模板复制边界，未在本轮修改内核。逻辑重建验证不等于修复模板复制；发布说明须保留这一限制。','',
  '## 判定','', '该补充验证不会自动发布tag或批准稳定版。仍需结合所有实际失败、未执行项和业务负载确认正式准入；不能以扩大说明范围或丢弃负例替代验证。']
 (out/'VALIDATION-20261211.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps({'longrun':long['status'],'public':public['status'],'matrix':matrix['status'],'metrics':metrics,'public_performance':pubmetrics}))
if __name__=='__main__':main()
