"""Application-side BGE128 encoding. Model weights remain outside PostgreSQL."""
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

ROOT=Path(__file__).resolve().parent.parent


class BGEEncoder:
    def __init__(self,device=None,*,profile=None,model_path=None):
        profile_path=Path(profile) if isinstance(profile,(str,Path)) else ROOT/'embedding-profile.json'
        if profile is None and not profile_path.exists():
            raise ValueError('Pass an embedding profile path or dict; model weights are not bundled with the client')
        self.profile=profile if isinstance(profile,dict) else json.loads(profile_path.read_text())
        self.device=device or ('mps' if torch.backends.mps.is_available() else 'cpu')
        base=Path.cwd() if isinstance(profile,dict) else profile_path.resolve().parent
        path=Path(model_path) if model_path is not None else base/self.profile['local_model_path']
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=False).eval().to(self.device)
        if self.device=='mps':self.model.half()
        if self.model.config.hidden_size!=self.profile['dimensions']:raise ValueError('Embedding dimensions differ from profile')

    def _encode(self,texts,query,batch_size=16):
        if query:texts=[self.profile['query_prefix']+text for text in texts]
        vectors=[]
        with torch.inference_mode():
            for start in range(0,len(texts),batch_size):
                batch=self.tokenizer(texts[start:start+batch_size],padding=True,truncation=True,
                    max_length=self.profile['max_length'],return_tensors='pt').to(self.device)
                cls=self.model(**batch).last_hidden_state[:,0].float()
                vectors.extend(torch.nn.functional.normalize(cls,dim=1).cpu().tolist())
        return vectors

    def encode_documents(self,texts):
        return self._encode(texts,query=False)

    def encode_queries(self,texts):
        return self._encode(texts,query=True)
