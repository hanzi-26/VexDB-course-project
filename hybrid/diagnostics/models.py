"""Pinned, offline Transformers inference; no model is installed inside PostgreSQL."""
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

HERE=Path(__file__).resolve().parent
MINILM_REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MINILM_PATH=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/MINILM_REVISION
BGE_PREFIX='Represent this sentence for searching relevant passages: '


def sync(device):
    if device=='mps':torch.mps.synchronize()


class Encoder:
    def __init__(self,name,device=None):
        self.name=name
        self.device=device or ('mps' if torch.backends.mps.is_available() else 'cpu')
        path=MINILM_PATH if name=='minilm' else HERE/'models/bge'
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False).eval().to(self.device)
        if self.device=='mps':self.model.half()
        self.dims=self.model.config.hidden_size

    def forward(self,batch):
        batch={key:value.to(self.device) for key,value in batch.items()}
        with torch.inference_mode():
            output=self.model(**batch).last_hidden_state.float()
            if self.name=='bge':vectors=output[:,0]
            else:
                mask=batch['attention_mask'].unsqueeze(-1)
                vectors=(output*mask).sum(1)/mask.sum(1).clamp(min=1)
            vectors=torch.nn.functional.normalize(vectors,dim=1)
        return vectors.cpu().numpy().astype(np.float32)

    def encode(self,texts,max_length,batch_size=16,query=False):
        texts=[BGE_PREFIX+t for t in texts] if query and self.name=='bge' else texts
        out=[]
        for start in range(0,len(texts),batch_size):
            batch=self.tokenizer(texts[start:start+batch_size],padding=True,truncation=True,max_length=max_length,return_tensors='pt')
            out.append(self.forward(batch))
        return np.concatenate(out)

    def document_ids(self,texts):
        return [self.tokenizer(t,add_special_tokens=False,truncation=False)['input_ids'] for t in texts]

    def encode_chunks(self,token_ids,window=126,overlap=32,batch_size=32):
        rows=[];owners=[]
        for owner,ids in enumerate(token_ids):
            if not ids:ids=[]
            for start in range(0,max(1,len(ids)),window-overlap):
                piece=ids[start:start+window]
                rows.append([self.tokenizer.cls_token_id,*piece,self.tokenizer.sep_token_id]);owners.append(owner)
                if start+window>=len(ids):break
        output=[]
        for start in range(0,len(rows),batch_size):
            selected=rows[start:start+batch_size]
            width=max(map(len,selected))
            input_ids=torch.full((len(selected),width),self.tokenizer.pad_token_id,dtype=torch.long)
            attention_mask=torch.zeros_like(input_ids)
            for i,ids in enumerate(selected):
                input_ids[i,:len(ids)]=torch.tensor(ids,dtype=torch.long)
                attention_mask[i,:len(ids)]=1
            batch={'input_ids':input_ids,'attention_mask':attention_mask}
            output.append(self.forward(batch))
        return np.concatenate(output),np.asarray(owners,dtype=np.int32)

    def query_latency(self,texts):
        for t in texts[:5]:self.encode([t],128,query=True)
        times=[]
        for t in texts:
            sync(self.device);start=perf_counter();self.encode([t],128,query=True);sync(self.device)
            times.append((perf_counter()-start)*1000)
        return times

    def close(self):
        del self.model;gc.collect()
        if self.device=='mps':torch.mps.empty_cache()


class Reranker:
    def __init__(self,device=None):
        self.device=device or ('mps' if torch.backends.mps.is_available() else 'cpu')
        path=HERE/'models/reranker'
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False).eval().to(self.device)
        if self.device=='mps':self.model.half()

    def score(self,query,texts,batch_size=16):
        scores=[]
        for start in range(0,len(texts),batch_size):
            chunk=texts[start:start+batch_size]
            inputs=self.tokenizer([query]*len(chunk),chunk,padding=True,truncation=True,max_length=512,return_tensors='pt').to(self.device)
            with torch.inference_mode():values=self.model(**inputs).logits[:,0].float().cpu().numpy()
            scores.extend(float(x) for x in values)
        if not np.isfinite(scores).all():raise ValueError('Non-finite reranker output')
        return scores

    def close(self):
        del self.model;gc.collect()
        if self.device=='mps':torch.mps.empty_cache()
