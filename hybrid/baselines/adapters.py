"""Native retrieval adapters. Common fusion and evaluation live in run_benchmark.py."""
from collections import Counter
import json
import time
import uuid

import psycopg
import requests


def batches(rows, n=128):
    for i in range(0, len(rows), n):
        yield rows[i:i+n]


class HTTP:
    def __init__(self, port):
        self.base = f'http://127.0.0.1:{port}'
        self.session = requests.Session()
        self.session.trust_env = False

    def req(self, method, path, body=None, raw=None):
        headers = {'Content-Type': 'application/json'}
        r = self.session.request(method, self.base+path, json=body, data=raw,
                                 headers=headers, timeout=180)
        if not r.ok:
            raise RuntimeError(f'{method} {path}: {r.status_code} {r.text[:1500]}')
        obj = r.json() if r.content else {}
        if isinstance(obj, dict) and (obj.get('errors') or obj.get('code', 0) not in (0, 200)):
            raise RuntimeError(f'{path}: {str(obj)[:1500]}')
        return obj


class Qdrant(HTTP):
    name = 'qdrant'
    def __init__(self):
        super().__init__(16333)

    def prepare(self, name, docs, vectors, tokens):
        self.collection = 'bench_'+name.replace('-', '_')
        self.vocab = {w: i for i,w in enumerate(sorted({t for ts in tokens for t in ts}))}
        self.req('PUT', f'/collections/{self.collection}', {
            'vectors': {'dense': {'size':384,'distance':'Cosine','hnsw_config':{'m':16,'ef_construct':128}}},
            'sparse_vectors': {'bm25': {'modifier':'idf','index':{'on_disk':False}}},
            'optimizers_config': {'indexing_threshold':1000}, 'shard_number':1})
        avg = sum(map(len,tokens))/len(tokens)
        rows=[]
        for i,(doc,v,ts) in enumerate(zip(docs,vectors,tokens,strict=True)):
            counts=Counter(ts)
            sparse=sorted((self.vocab[w],float(tf*2.2/(tf+1.2*(.25+.75*len(ts)/avg)))) for w,tf in counts.items())
            rows.append({'id':i,'vector':{'dense':v.tolist(),'bm25':{'indices':[x[0] for x in sparse],'values':[x[1] for x in sparse]}},
                         'payload':{'text':' '.join(ts),'content':doc['title']+'\n'+doc['text']}})
        for b in batches(rows): self.req('PUT',f'/collections/{self.collection}/points?wait=true',{'points':b})
        for _ in range(180):
            info=self.req('GET',f'/collections/{self.collection}')['result']
            if info['status']=='green' and info['points_count']==len(docs) and (len(docs)<1000 or info['indexed_vectors_count']>=len(docs)): break
            time.sleep(1)
        else: raise RuntimeError('Qdrant index did not become ready')
        self.metadata={'sparse':'Precomputed BM25 TF/length normalization; engine IDF modifier; static corpus average length','collection':info}

    def search(self, mode, terms, vector):
        if mode=='bm25':
            ids=sorted(self.vocab[t] for t in terms if t in self.vocab)
            if not ids: return []
            query={'indices':ids,'values':[1.0]*len(ids)}
        else: query=vector.tolist()
        obj=self.req('POST',f'/collections/{self.collection}/points/query',{'using':'bm25' if mode=='bm25' else 'dense',
                     'query':query,'limit':51,'with_payload':False,'params':{'hnsw_ef':100}})
        return [int(p['id']) for p in obj['result']['points']]

    def cleanup(self): self.req('DELETE',f'/collections/{self.collection}')


class Elastic(HTTP):
    name='elasticsearch'
    def __init__(self): super().__init__(19200)
    def prepare(self,name,docs,vectors,tokens):
        self.collection='bench_'+name.replace('-','_')
        self.req('PUT','/'+self.collection,{
            'settings':{'number_of_shards':1,'number_of_replicas':0,'refresh_interval':'-1',
                        'similarity':{'default':{'type':'BM25','k1':1.2,'b':.75}},
                        'analysis':{'analyzer':{'shared':{'type':'custom','tokenizer':'whitespace','filter':[]}}}},
            'mappings':{'properties':{'text':{'type':'text','analyzer':'shared'},'content':{'type':'text','index':False},
                'embedding':{'type':'dense_vector','dims':384,'similarity':'cosine',
                             'index_options':{'type':'hnsw','m':16,'ef_construction':128}}}}})
        for b in batches(list(enumerate(docs)),128):
            lines=[]
            for i,doc in b:
                lines += [json.dumps({'index':{'_index':self.collection,'_id':str(i)}}),json.dumps({
                    'text':' '.join(tokens[i]),'content':doc['title']+'\n'+doc['text'],'embedding':vectors[i].tolist()})]
            self.req('POST','/_bulk',raw='\n'.join(lines)+'\n')
        self.req('POST',f'/{self.collection}/_refresh')
        self.req('POST',f'/{self.collection}/_forcemerge?max_num_segments=1')
        count=self.req('GET',f'/{self.collection}/_count')['count']
        if count!=len(docs): raise RuntimeError(f'Elastic count {count}')
        self.metadata={'index_stats':self.req('GET',f'/{self.collection}/_stats/store,segments')}
    def search(self,mode,terms,vector):
        if mode=='bm25': body={'query':{'match':{'text':{'query':' '.join(terms),'operator':'or'}}},'size':51,'_source':False}
        else: body={'knn':{'field':'embedding','query_vector':vector.tolist(),'k':51,'num_candidates':100},'size':51,'_source':False}
        return [int(p['_id']) for p in self.req('POST',f'/{self.collection}/_search',body)['hits']['hits']]
    def cleanup(self): self.req('DELETE','/'+self.collection)


class Weaviate(HTTP):
    name='weaviate'
    def __init__(self): super().__init__(18080)
    def prepare(self,name,docs,vectors,tokens):
        self.collection='Bench'+name.replace('-','').capitalize()
        self.req('POST','/v1/schema',{'class':self.collection,'vectorizer':'none',
            'vectorIndexConfig':{'distance':'cosine','ef':100,'maxConnections':16,'efConstruction':128},
            'invertedIndexConfig':{'bm25':{'k1':1.2,'b':.75},'stopwords':{'preset':'none'}},
            'properties':[{'name':'nid','dataType':['int'],'indexFilterable':False,'indexSearchable':False},
                          {'name':'text','dataType':['text'],'tokenization':'whitespace'},
                          {'name':'content','dataType':['text'],'indexSearchable':False,'indexFilterable':False}]})
        rows=[{'class':self.collection,'id':str(uuid.UUID(int=i+1)),
               'properties':{'nid':i,'text':' '.join(tokens[i]),'content':d['title']+'\n'+d['text']},'vector':vectors[i].tolist()}
              for i,d in enumerate(docs)]
        for b in batches(rows):
            result=self.req('POST','/v1/batch/objects',{'objects':b})
            errors=[r for r in result if r.get('result',{}).get('errors')]
            if errors: raise RuntimeError(str(errors[:1]))
        count=self.req('POST','/v1/graphql',{'query':'{Aggregate{'+self.collection+'{meta{count}}}}'})['data']['Aggregate'][self.collection][0]['meta']['count']
        if count!=len(docs): raise RuntimeError(f'Weaviate count {count}')
        self.metadata={'schema':self.req('GET','/v1/schema/'+self.collection)}
    def search(self,mode,terms,vector):
        if mode=='bm25': argument='bm25:{query:'+json.dumps(' '.join(terms))+',properties:["text"]}'
        else: argument='nearVector:{vector:'+json.dumps(vector.tolist())+'}'
        obj=self.req('POST','/v1/graphql',{'query':'{Get{'+self.collection+'(limit:51,'+argument+'){nid}}}'})
        return [int(p['nid']) for p in obj['data']['Get'][self.collection]]
    def cleanup(self): self.req('DELETE','/v1/schema/'+self.collection)


class Milvus(HTTP):
    name='milvus'
    def __init__(self): super().__init__(19530)
    def call(self,endpoint,body=None):
        return self.req('POST','/v2/vectordb/'+endpoint,{'collectionName':self.collection,**(body or {})})
    def prepare(self,name,docs,vectors,tokens):
        self.collection='bench_'+name.replace('-','_')
        fields=[{'fieldName':'id','dataType':'Int64','isPrimary':True},
                {'fieldName':'text','dataType':'VarChar','elementTypeParams':{'max_length':65535,'enable_analyzer':True,
                    'analyzer_params':{'tokenizer':'whitespace','filter':[]}}},
                {'fieldName':'content','dataType':'VarChar','elementTypeParams':{'max_length':65535}},
                {'fieldName':'sparse','dataType':'SparseFloatVector'},
                {'fieldName':'embedding','dataType':'FloatVector','elementTypeParams':{'dim':384}}]
        self.call('collections/create',{'schema':{'autoId':False,'enabledDynamicField':False,'fields':fields,
            'functions':[{'name':'bm25','type':'BM25','inputFieldNames':['text'],'outputFieldNames':['sparse'],'params':{}}]},
            'indexParams':[{'fieldName':'embedding','indexName':'dense_idx','indexType':'HNSW','metricType':'COSINE',
                            'params':{'M':16,'efConstruction':128}},
                           {'fieldName':'sparse','indexName':'sparse_idx','indexType':'SPARSE_INVERTED_INDEX','metricType':'BM25',
                            'params':{'inverted_index_algo':'DAAT_MAXSCORE','bm25_k1':1.2,'bm25_b':.75}}],
            'consistencyLevel':'Strong'})
        rows=[{'id':i,'text':' '.join(tokens[i]),'content':d['title']+'\n'+d['text'],'embedding':vectors[i].tolist()} for i,d in enumerate(docs)]
        for b in batches(rows): self.call('entities/insert',{'data':b})
        self.call('collections/flush')
        self.call('collections/load')
        for _ in range(180):
            info=self.call('collections/get_load_state')
            if info.get('data',{}).get('loadState')=='LoadStateLoaded': break
            time.sleep(1)
        else: raise RuntimeError(f'Milvus not ready {info}')
        info=self.call('collections/get_stats')
        if int(info['data']['rowCount'])!=len(docs): raise RuntimeError(f'Milvus count {info}')
        self.metadata={'stats':info,'description':self.call('collections/describe')}
    def search(self,mode,terms,vector):
        obj=self.call('entities/search',{'data':[' '.join(terms)] if mode=='bm25' else [vector.tolist()],
            'annsField':'sparse' if mode=='bm25' else 'embedding','limit':51,'outputFields':['id'],
            'consistencyLevel':'Strong','searchParams':{'metric_type':'BM25' if mode=='bm25' else 'COSINE',
            'params':{'drop_ratio_search':0} if mode=='bm25' else {'ef':100}}})
        return [int(p['id']) for p in obj['data']]
    def cleanup(self): self.call('collections/drop')


class PG:
    def __init__(self,name):
        self.name=name
        self.port=15541 if name=='pgtext' else 15542
        self.conn=psycopg.connect(host='127.0.0.1',port=self.port,user='postgres',password='benchmark_local_only',dbname='postgres',autocommit=True)
    def prepare(self,name,docs,vectors,tokens):
        c=self.conn
        c.execute('CREATE EXTENSION IF NOT EXISTS vector')
        c.execute('CREATE EXTENSION IF NOT EXISTS '+('pg_textsearch' if self.name=='pgtext' else 'pg_search'))
        self.collection='bench_'+name.replace('-','_')
        c.execute(f'CREATE TABLE {self.collection}(id bigint PRIMARY KEY, text text, content text, embedding vector(384))')
        with c.cursor().copy(f'COPY {self.collection} FROM STDIN') as copy:
            for i,d in enumerate(docs):
                copy.write_row((i,' '.join(tokens[i]),d['title']+'\n'+d['text'],json.dumps(vectors[i].tolist())))
        c.execute(f'CREATE INDEX {self.collection}_dense ON {self.collection} USING hnsw(embedding vector_cosine_ops) WITH(m=16,ef_construction=128)')
        if self.name=='pgtext':
            c.execute(f"CREATE INDEX {self.collection}_bm25 ON {self.collection} USING bm25(text) WITH(text_config='simple', k1=1.2,b=0.75)")
        else:
            c.execute(f'''CREATE INDEX {self.collection}_bm25 ON {self.collection} USING bm25(id,text) WITH(key_field='id',text_fields='{{"text":{{"tokenizer":{{"type":"whitespace"}}}}}}')''')
        c.execute(f'VACUUM ANALYZE {self.collection}')
        c.execute('CHECKPOINT')
        c.execute('SET hnsw.ef_search=100')
        self.metadata={'extensions':c.execute("SELECT extname,extversion FROM pg_extension").fetchall(),
            'relation_bytes':c.execute(f"SELECT pg_total_relation_size('{self.collection}'),pg_indexes_size('{self.collection}')").fetchone()}
    def search(self,mode,terms,vector):
        if mode=='vector':
            query=f'SELECT id FROM {self.collection} ORDER BY embedding <=> %s::vector LIMIT 51'
            args=(json.dumps(vector.tolist()),)
        elif self.name=='pgtext':
            query=f"SELECT id FROM {self.collection} ORDER BY text <@> to_bm25query(%s, '{self.collection}_bm25') LIMIT 51"
            args=(' '.join(terms),)
        else:
            query=f'SELECT id FROM {self.collection} WHERE text ||| %s ORDER BY paradedb.score(id) DESC LIMIT 51'
            args=(' '.join(terms),)
        return [int(r[0]) for r in self.conn.execute(query,args,prepare=False).fetchall()]
    def cleanup(self):
        self.conn.execute(f'DROP TABLE {self.collection}')
        self.conn.close()


class Vexdb:
    name='vexdb'
    def __init__(self):
        self.conn=psycopg.connect(host='127.0.0.1',port=15543,user='postgres',password='benchmark_local_only',dbname='postgres',autocommit=True)
    def prepare(self,name,docs,vectors,tokens):
        from evaluate import import_documents
        from beir_benchmark import tokenize
        self.conn.execute('CREATE EXTENSION IF NOT EXISTS vexdb_lite')
        import_documents(self.conn,docs,vectors,name,tokenize=tokenize)
        self.conn.execute('VACUUM ANALYZE vexdb_hybrid.docs')
        self.conn.execute('VACUUM ANALYZE vexdb_hybrid.postings')
        self.conn.execute('SET vexdb.ef_search=100')
        self.conn.execute('CHECKPOINT')
        self.metadata={'extension':'1.11','relation_bytes':self.conn.execute("SELECT sum(pg_total_relation_size(c.oid)) FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='vexdb_hybrid' AND c.relkind='r'").fetchone()[0]}
    def search(self,mode,terms,vector):
        if mode=='bm25':
            sql='SELECT doc_id FROM vexdb_hybrid.bm25_search(%s,51)';args=(terms,)
        elif mode=='vector':
            sql='SELECT doc_id FROM vexdb_hybrid.docs ORDER BY embedding <=> %s::floatvector LIMIT 51';args=(json.dumps(vector.tolist()),)
        elif mode=='bounded111':
            sql="SELECT doc_id FROM vexdb_hybrid.bounded_search_forward(%s,%s::floatvector,11,50,128,.5,'rrf')";args=(terms,json.dumps(vector.tolist()))
        return [int(r[0])-1 for r in self.conn.execute(sql,args,prepare=False).fetchall()]
    def cleanup(self):
        self.conn.execute('DROP EXTENSION vexdb_lite CASCADE')
        self.conn.execute('DROP SCHEMA IF EXISTS vexdb_hybrid CASCADE')
        self.conn.execute('DROP TABLE IF EXISTS public.miracl_import')
        self.conn.close()


def create(name):
    factories={'qdrant':Qdrant,'elasticsearch':Elastic,'weaviate':Weaviate,'milvus':Milvus,'vexdb':Vexdb}
    return factories[name]() if name in factories else PG(name)
