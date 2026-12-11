# VexDB hybrid client 0.2.0rc1

Release candidate for PostgreSQL 18 / Linux ARM64, public-schema floatvector and the existing VexDB hybrid 1.12 API. Native extension binaries, models, corpus data and credentials are not bundled. Current executable validation uses CPython 3.14; Python >=3.10 is the source compatibility requirement, not a completed multi-version certification.

The existing `search` API and default scoring remain unchanged. The opt-in server-side exact plans retain the original ANN window, BM25 window, normalization, weights and tie order. They do not guarantee lower latency for every query or workload. Deploy only after calibration and validation on your hardware.

```python
from hybrid_client.server_exact import install_server_exact, search_server_exact

# Explicit, transactional DDL; run as the corpus owner in a maintenance window.
install_server_exact(conn)
hits = search_server_exact(conn, vector, tokens, access="doc_batch")
```

Four invoker-rights, STABLE functions are added. Original functions, corpus, models and indexes are not replaced. Existing table grants and RLS continue to apply; BM25 corpus statistics remain global, not tenant-local. No performance profile is enabled by default. Database errors are propagated, not silently retried.

Rollback:

```python
from hybrid_client.server_exact import uninstall_server_exact
uninstall_server_exact(conn)
# Existing hybrid_client.search remains available.
```

Installation is not idempotent: collisions fail and roll back the whole installation rather than replacing unknown functions. Do not drop the new functions while dependent applications are in use. This package does not install the underlying VexDB native extension.

Verification sources are in tests/server_exact_api.py and diagnostics/server_exact_trial.py (or tests/ and diagnostics/ in the course-repository layout). Integration tests use dedicated rollback-only fixtures. Published performance claims must include all quality metrics, P50/P95/P99, concurrency, environment and negative results; cached-embedding throughput is not end-to-end model-serving throughput.

Release approval is separate from wheel creation: the release evidence/manifest records remaining gaps. A prerelease wheel is not a claim of universal production readiness.

Known inherited native limitation: the current native graph implementation uses the PostgreSQL visibility-map fork number for its vector storage. PostgreSQL18's default WAL-logged CREATE DATABASE TEMPLATE copying can report invalid page headers on an existing vector index. Do not treat this as permission to zero or repair files. Release validation rebuilds isolated corpora from original text/vectors; prefer a tested logical backup/restore workflow rather than default binary template copying. This client release does not fix or certify native database-template copying.
