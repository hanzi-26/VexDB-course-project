"""Queued gap checks: isolated lifecycle/recovery and sleep-aware load tests."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
import uuid
import readiness_background as base
from readiness_load_v2 import run
from sift_concurrency import ROOT,settings,now,write_json
from hybrid_client.window_sql import scored_window
import psycopg
from psycopg import sql


def docker(*args,**kwargs):
    return subprocess.run(['docker',*args],check=True,**kwargs)


def snapshot(config,db):
    with psycopg.connect(**config,dbname=db,autocommit=True) as c:
        base.opt.configure(c)
        count=c.execute('SELECT count(*) FROM vexdb_hybrid.docs').fetchone()[0]
        digest=c.execute("SELECT md5(string_agg(doc_id::text||content||tokens::text||embedding::text||coalesce(category,''),'|' ORDER BY doc_id)) FROM vexdb_hybrid.docs").fetchone()[0]
        scores=scored_window(c,'[1,0,0]',['database','search'],depth=100)
    return {'rows':count,'digest':digest,'ranked':[(d,float(s)) for d,s in scores],
            'statistics':base.audit(config,db,count)}


def ready(config):
    for _ in range(90):
        try:
            with psycopg.connect(**config,dbname='postgres',autocommit=True) as c:c.execute('SELECT 1')
            return
        except psycopg.OperationalError:sleep(1)
    raise RuntimeError('Disposable database startup timed out')


def compatible_image(out):
    """Resolve a locally available image, requiring exact library/SQL hashes."""
    source='vexdb-hybrid-pg18'
    inspect=lambda fmt:subprocess.check_output(['docker','inspect','--format',fmt,source],text=True).strip()
    requested=inspect('{{.Image}}');tag=inspect('{{.Config.Image}}')
    ext='/usr/share/postgresql/18/extension/'
    versions=['1.2','1.3','1.4','1.5','1.6','1.7','1.8','1.9','1.10','1.11']
    paths=['/usr/lib/postgresql/18/lib/vexdb_lite.so',ext+'vexdb_lite.control',ext+'vexdb_lite--1.2.sql']
    paths += [ext+f'vexdb_lite--{a}--{b}.sql' for a,b in zip(versions,versions[1:])]
    expected=subprocess.check_output(['docker','exec',source,'sha256sum',*paths],text=True)
    for candidate in dict.fromkeys((requested,tag,'vexdb-lite-course:hybrid')):
        result=subprocess.run(['docker','image','inspect','--format','{{.Id}}',candidate],capture_output=True,text=True)
        if result.returncode:continue
        image=result.stdout.strip()
        actual=subprocess.check_output(['docker','run','--rm','--entrypoint','sha256sum',image,*paths],text=True)
        if actual!=expected:continue
        write_json(out/'image-provenance.json',{'requested_source_image':requested,'selected_image':image,
            'selected_reference':candidate,'library_and_sql_sha256':actual.splitlines(),
            'compatibility':'exact native library, control and 1.2-through-1.11 SQL hashes match running source'})
        return image
    raise RuntimeError('No available image matches the running native library and extension SQL')


def lifecycle(out,repair_backup=False,image_override=None,target_version='1.11',api_validation=False):
    out.mkdir(parents=True,exist_ok=True)
    image=(subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',image_override],text=True).strip()
           if image_override else compatible_image(out))
    name='vexdb-gapcheck-'+uuid.uuid4().hex[:10]
    secret=out/'.container.env';secret.write_text('POSTGRES_PASSWORD='+uuid.uuid4().hex+'\n');secret.chmod(0o600)
    config={'host':'127.0.0.1','port':15435,'user':'postgres',
            'password':secret.read_text().strip().split('=',1)[1],'connect_timeout':3}
    cases=[];created=False
    try:
        docker('run','-d','--name',name,'--label','vexdb.purpose=isolated-readiness',
            '--cpus=2','--memory=2g','--shm-size=256m','--env-file',str(secret),
            '-p','127.0.0.1:15435:5432',image,'postgres','-c','shared_preload_libraries=vexdb_lite',stdout=subprocess.DEVNULL)
        created=True;ready(config)
        # Existing regression script receives only the disposable container name.
        with (out/'install-upgrade-regression.log').open('w') as log:
            docker('exec',name,'pg_isready','-U','postgres',stdout=log,stderr=subprocess.STDOUT)
            subprocess.run(['bash',str(ROOT/'tests/run.sh'),name],cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)
        if api_validation:
            with psycopg.connect(**config,dbname='postgres',autocommit=True) as c:c.execute('CREATE DATABASE api_contract')
            with psycopg.connect(**config,dbname='api_contract',autocommit=True) as c:
                c.execute('CREATE EXTENSION vexdb_lite');c.execute('SELECT vexdb_hybrid.init_corpus(3)')
            sys.path.insert(0,str(ROOT/'tests'))
            from api112 import validate
            write_json(out/'api-contract.json',validate(config,'api_contract'))
        for legacy in (False,True):
            db='legacy' if legacy else 'fresh';case={'case':db}
            try:
                with psycopg.connect(**config,dbname='postgres',autocommit=True) as c:c.execute('CREATE DATABASE '+db)
                with psycopg.connect(**config,dbname=db,autocommit=True) as c:
                    c.execute("CREATE EXTENSION vexdb_lite VERSION '1.2'" if legacy else 'CREATE EXTENSION vexdb_lite')
                    if legacy:c.execute("ALTER EXTENSION vexdb_lite UPDATE TO '1.3'")
                    c.execute('SELECT vexdb_hybrid.init_corpus(3)')
                    rows=[(i,'recovery fixture '+str(i),['database','search','term'+str(i%17)],json.dumps([math.cos(i),math.sin(i),.1]),'a' if i%2 else 'b') for i in range(1,501)]
                    with c.transaction():
                        with c.cursor() as cur:cur.executemany('INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding,category) VALUES(%s,%s,%s,%s::floatvector,%s)',rows)
                    if legacy:c.execute(sql.SQL('ALTER EXTENSION vexdb_lite UPDATE TO {}').format(sql.Literal(target_version)))
                    actual=c.execute("SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'").fetchone()[0]
                    assert actual==target_version,'Unexpected extension version'
                    c.execute("CREATE ROLE audit_reader_"+db+" NOLOGIN")
                    c.execute('GRANT USAGE ON SCHEMA vexdb_hybrid,public TO audit_reader_'+db)
                    c.execute('GRANT SELECT ON ALL TABLES IN SCHEMA vexdb_hybrid TO audit_reader_'+db)
                    c.execute('SET ROLE audit_reader_'+db)
                    scored_window(c,'[1,0,0]',['database'],depth=50)
                    try:
                        c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(999,'denied',ARRAY['denied'],'[1,0,0]')")
                    except psycopg.errors.InsufficientPrivilege:pass
                    else:raise AssertionError('Read-only role unexpectedly wrote documents')
                    c.execute('RESET ROLE')
                    before=snapshot(config,db)
                    with c.transaction(force_rollback=True):c.execute("UPDATE vexdb_hybrid.docs SET tokens=ARRAY['rollback'],embedding='[0,1,0]' WHERE doc_id=1")
                    assert snapshot(config,db)==before,'Rollback changed persistent state'
                docker('restart','--time','30',name,stdout=subprocess.DEVNULL);ready(config)
                assert snapshot(config,db)==before,'Graceful restart changed state'
                # Commit a row, then leave another transaction uncommitted at SIGKILL.
                with psycopg.connect(**config,dbname=db,autocommit=True) as c:
                    c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(501,'committed',ARRAY['database'],'[1,0,0]')")
                committed=snapshot(config,db)
                pending=psycopg.connect(**config,dbname=db)
                pending.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(502,'uncommitted',ARRAY['search'],'[0,1,0]')")
                try:
                    docker('kill','--signal','KILL',name,stdout=subprocess.DEVNULL)
                finally:pending.close()
                docker('start',name,stdout=subprocess.DEVNULL);ready(config)
                recovered=snapshot(config,db)
                assert recovered==committed,'Crash recovery lost commit or retained uncommitted data'
                assert recovered['statistics']['passed'],'Recovered statistics inconsistent'
                if repair_backup:
                    repair=(ROOT/'hybrid_client/sql/repair_backup_membership.sql').read_text()
                    with psycopg.connect(**config,dbname=db,autocommit=True) as c:
                        c.execute(repair);c.execute(repair)  # idempotence
                    assert snapshot(config,db)==committed,'Backup repair changed data or ranking'
                    case['backup_membership_repair_verified']=True
                archive=out/(db+'.dump')
                with archive.open('wb') as f:docker('exec',name,'pg_dump','-U','postgres','-Fc',db,stdout=f)
                restore=db+'_restored'
                with psycopg.connect(**config,dbname='postgres',autocommit=True) as c:c.execute('CREATE DATABASE '+restore)
                with archive.open('rb') as f:docker('exec','-i',name,'pg_restore','-U','postgres','--exit-on-error','-d',restore,stdin=f)
                restored=snapshot(config,restore)
                assert restored['rows']==committed['rows'] and restored['digest']==committed['digest'],'Logical backup lost data'
                assert restored['statistics']['passed'],'Restored BM25 statistics inconsistent'
                with psycopg.connect(**config,dbname=restore,autocommit=True) as c:
                    c.execute("INSERT INTO vexdb_hybrid.docs(doc_id,content,tokens,embedding) VALUES(503,'postrestore',ARRAY['restored','database'],'[1,0,0]')")
                    assert base.audit(config,restore,502)['passed'],'Restored triggers failed on insert'
                    c.execute("UPDATE vexdb_hybrid.docs SET tokens=ARRAY['changed'] WHERE doc_id=503")
                    assert base.audit(config,restore,502)['passed'],'Restored triggers failed on update'
                    c.execute('DELETE FROM vexdb_hybrid.docs WHERE doc_id=503')
                    assert base.audit(config,restore,501)['passed'],'Restored triggers failed on delete'
                # Rebuilt approximate graph need not reproduce the same ANN order.
                case.update(passed=True,checks=['read_only_role','rollback','graceful_restart','committed_crash_recovery',
                    'uncommitted_crash_rollback','pg_dump_restore','statistics'],rows=restored['rows'])
            except Exception as exc:
                case.update(passed=False,error=str(exc),error_type=type(exc).__name__)
            cases.append(case);write_json(out/'results.json',{'cases':cases,'fixture':'500 synthetic 3D rows for correctness only; not a performance benchmark','source_image':image})
        return cases
    finally:
        if created:
            with (out/'container.log').open('w') as f:
                subprocess.run(['docker','logs',name],stdout=f,stderr=subprocess.STDOUT)
            subprocess.run(['docker','rm','-f','-v',name],check=True,stdout=subprocess.DEVNULL)
        secret.unlink(missing_ok=True)


def report(out,state):
    write_json(out/'summary.json',state)
    lines=['# 工程测试查漏补缺','',f"状态：{state['status']}；阶段：{state['stage']}；更新：{now()}。",'',
        '不覆盖主队列原始测量，不修改默认检索配置。队列独占评测锁，重启/崩溃测试只针对新建容器。','',
        '新增：休眠/时钟异常自动判无效；成功/错误/拒绝/未发送核算；响应/服务/排队延迟拆分；5秒资源采样；Poisson及突发负载；低权限角色及新装/升级回归；独立容器重启、崩溃恢复、备份恢复。','',
        '业务SLO、百万篇真实语料、其他PG/CPU平台、业务权限隔离验收仍未覆盖；不据此宣称已全面工业级合格。']
    if state.get('lifecycle'):lines+=['', '恢复测试：', '```json',json.dumps(state['lifecycle'],ensure_ascii=False,indent=2),'```']
    for r in state['loads']:
        lines.append(f"\n{r['mode']} / {r['arrivals']}：有效={r['measurement_valid']}，失败比例={r['counts']['failure_fraction_of_attempted']}，P99={r['latencies_success_only']['response_ms']['99']} ms。")
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--repair-backup',action='store_true')
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Use a fresh directory')
    state={'status':'waiting','stage':'waiting_for_current_benchmarks','started':now(),'pid':os.getpid(),'loads':[]};report(out,state)
    source_paths=['diagnostics/readiness_gaps.py','diagnostics/readiness_load_v2.py',
        'diagnostics/load_accounting.py','diagnostics/readiness_background.py',
        'hybrid_client/window_sql.py','hybrid_client/sql/window_fused.sql','hybrid_client/sql/repair_backup_membership.sql','embedding-profile.json']
    write_json(out/'manifest.json',{'sources_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths},
        'python':__import__('sys').version,'psycopg':psycopg.__version__,
        'embedding_profile':json.loads((ROOT/'embedding-profile.json').read_text()),
        'business_slo':None,'remaining_gaps':['million-document hybrid scale','other PG majors and CPU platforms',
            'independent business holdout relevance','category/tenant authorization contract'],
        'policy':'Evidence-only; no automatic industrial-grade certification. Incomplete, invalid or failed checks remain explicit.'})
    lock=(ROOT/'baselines/runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    try:
        state.update(status='running',stage='isolated_lifecycle');report(out,state)
        state['lifecycle']=lifecycle(out/'lifecycle',repair_backup=args.repair_backup);report(out,state)
        if args.smoke:
            status='complete' if all(c['passed'] for c in state['lifecycle']) else 'complete_with_failures'
            state.update(status=status,stage='lifecycle_complete');report(out,state);return
        scale=json.loads((ROOT/'diagnostics/results/readiness-20261202/scale100k/context.json').read_text())
        ids=scale['ids'];queries=[tuple(q) for q in scale['prepared']];config=settings()
        db='vexdb_gap_quora100k_20261202';base.clone(config,scale['database'],db)
        for mode in ('native_minimal','our_hybrid','sql50','sql20'):
            for pattern in ('poisson','burst'):
                state['stage']=mode+':'+pattern;report(out,state)
                state['loads'].append(run(config,db,ids,queries,mode,500,180,pattern,out/(mode+'-'+pattern)))
                report(out,state)
        for mode in ('native_minimal','sql50','sql20'):
            state['stage']=mode+':clock_safe_soak';report(out,state)
            state['loads'].append(run(config,db,ids,queries,mode,200,1800,'steady',out/(mode+'-soak')))
            report(out,state)
        for mode in ('sql50','sql20'):
            state['stage']=mode+':read_write';report(out,state)
            state['loads'].append(run(config,db,ids+['__writer__'],queries,mode,200,180,'poisson',out/(mode+'-write'),True))
            check=base.audit(config,db,len(ids));write_json(out/(mode+'-stats.json'),check)
            if not check['passed']:raise RuntimeError('Statistics mismatch after concurrent writes')
            report(out,state)
        status='complete' if all(c['passed'] for c in state['lifecycle']) else 'complete_with_failures'
        state.update(status=status,stage='complete',finished=now());report(out,state)
    except BaseException as exc:
        state.update(status='failed',error=str(exc));report(out,state);raise


if __name__=='__main__':main()
