# VexDB hybrid client 0.3.0rc2

PG18/Linux ARM64 optional client for the unmodified public-schema VexDB1.12 hybrid API. Original search and defaults remain unchanged. This candidate adds an independently approved specialization of the default balanced query. Production approval is empty. Neither optimization is active in search().

```python
from hybrid_client.balanced import (
    BalancedPolicy, install_balanced, search_balanced, uninstall_balanced,
)

install_balanced(conn)  # Owner, once per database
policy = BalancedPolicy({"validated-deployment-v1"})
hits = search_balanced(conn, vector, tokens, policy=policy,
                       context_id="validated-deployment-v1")
uninstall_balanced(conn)  # After reverting callers to search()
```

The specialized function uses fixed Top10, ANN100, BM25 depth 50 and text weight 0.3. It chooses a static branch after PostgreSQL cleans and deduplicates terms. The point branch reads document lengths in the original scan and aggregates only matching postings. The forward branch also reads tokens. Both explicitly re-sort the 101 ANN hits after exclusion before taking 100. Preserving this sort is necessary for score normalization at the ANN batch boundary. A separate BalancedPolicy is required. A missing approval, category filter or non-default option uses search() once. Approved SQL errors propagate. No new index or inference step is required. The existing 0.3.0rc1 API below remains available independently.


```python
from hybrid_client.plan_cache import (
    install_plan_cache, uninstall_plan_cache,
    PlanCachePolicy, search_with_plan_cache, plan_cache_decision,
)

# Explicit owner DDL; collision rejects and rolls back, no original replacement.
install_plan_cache(conn)

# Approve only after calibration on this corpus/index/environment/concurrency.
policy = PlanCachePolicy(frozenset({"my-corpus-rev1:16-readers"}))
hits = search_with_plan_cache(
    conn, vector, tokens,
    policy=policy, context_id="my-corpus-rev1:16-readers",
)
# Unknown/missing context, filters or changed options use original search once.
# Without policy, this API also defaults to original search.

uninstall_plan_cache(conn)
```

Context IDs are caller-owned deployment identifiers, not security controls or automatic concurrency detection. There is no built-in dataset whitelist. Approval must cover corpus/index revisions, hardware, concurrency and write regime; recalibrate after changes. The supported optimized request contract is unfiltered Top10/ANN100/BM25-50/text-weight0.3/auto scoring. Other requests preserve the original API. Database errors propagate; an approved context with a missing optional function raises an error rather than silently retrying.

The installer verifies PostgreSQL18, extension1.12, original PLpgSQL scoring body, STABLE and invoker attributes. Unsupported/customized contracts are rejected. Installation adds one STABLE invoker function using generic plan reuse; no model/table/index or original function is changed. Installation is not idempotent. Uninstall removes only the optional function, without CASCADE; existing dependencies cause an explicit error.

Same candidates, BM25 formula, normalization and tie order are retained. Row-level security remains invoker-side, while BM25 global corpus statistics are not tenant-local. Category filtering is a business filter, not authorization. The new wrapper falls back on category-filtered requests because their performance was not admitted, even though server semantic parity is validated separately.

Prior prototype evidence:1,074 ranking-equivalent queries across seven observed public/development datasets;11/14 workload/concurrency contexts met QPS+5%,P95-5%,P99 non-worse. NFCorpus1-client and Quora1/16-client failed the joint gate. Those observations are not hardcoded production approvals. Measurements exclude tokenization/model inference; prior throughput cannot be claimed for this wheel until its own paired test. Planning/execution mechanism probes use instrumented identical SQL and are separate from throughput measurements.

0.2.0rc1 remains frozen and its wheel is retained for rollback. This new candidate requires its own installed-wheel validation and CI evidence. No stable-release approval follows from building a wheel.

Inherited native limitation: current vector storage reuses the PostgreSQL visibility-map fork. Default binary database-template copying can fail page validation. This client does not repair that native storage boundary. Use tested logical rebuild/restore procedures; never zero or repair original files as part of these tests.
