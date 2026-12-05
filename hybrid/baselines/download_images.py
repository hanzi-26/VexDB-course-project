"""Download pinned official baseline images and record their actual digests."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import threading
import time

ROOT=Path(__file__).resolve().parent
IMAGES=[
 ("pgvector","pgvector/pgvector:0.8.7-pg18-trixie"),
 ("paradedb","paradedb/paradedb:0.27.1"),
 ("qdrant","qdrant/qdrant:v1.20.2"),
 ("milvus","milvusdb/milvus:v3.0.6"),
 ("milvus-etcd","quay.io/coreos/etcd:v3.5.25"),
 ("milvus-minio","milvusdb/minio:RELEASE.2024-12-18T13-15-44Z"),
 ("weaviate","cr.weaviate.io/semitechnologies/weaviate:1.41.0"),
 ("elasticsearch","docker.elastic.co/elasticsearch/elasticsearch:9.5.7"),
]
LOCK=threading.Lock()
records={}
state=ROOT/"download-status.json"


def save():
    temp=state.with_suffix(".tmp")
    temp.write_text(json.dumps(records,indent=2)+"\n")
    temp.replace(state)


def download(item):
    name,image=item
    path=ROOT/"logs"/f"{name}.log"
    with LOCK:
        records[name]={"image":image,"state":"downloading","started":datetime.now(timezone.utc).isoformat()}
        save()
    platform="linux/arm64"
    for attempt in range(3):
        with path.open("a") as log:
            result=subprocess.run(["docker","pull","--platform",platform,image],
                                  stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        if result.returncode==0:
            found=json.loads(subprocess.check_output(["docker","image","inspect",image],text=True))[0]
            record={"image":image,"state":"downloaded","platform":found["Os"]+"/"+found["Architecture"],
                    "image_id":found["Id"],"repo_digests":found.get("RepoDigests",[]),"size_bytes":found["Size"]}
            with LOCK:
                records[name]=record
                save()
            print(f"{name}: downloaded {record['platform']} {record['size_bytes']} bytes",flush=True)
            return
        output=path.read_text()
        if platform=="linux/arm64" and any(term in output.lower() for term in (
            "no matching manifest","no match for platform","does not match the specified platform")):
            platform="linux/amd64"
        if attempt<2:
            time.sleep(2)
    with LOCK:
        records[name].update(state="failed",log=str(path))
        save()
    print(f"{name}: failed, see {path}",flush=True)


(ROOT/"logs").mkdir(exist_ok=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    jobs=[pool.submit(download,item) for item in IMAGES]
    for job in jobs:
        job.result()
if any(r["state"]!="downloaded" for r in records.values()):
    raise SystemExit("Some image downloads failed; inspect download-status.json")
(ROOT/"manifests/images.lock.json").write_text(json.dumps(records,indent=2)+"\n")
print("All baseline images downloaded and pinned.",flush=True)
