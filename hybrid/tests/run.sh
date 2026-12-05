#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
container=${1:-vexdb-hybrid-pg18}
test_db="vexdb_hybrid_test_$$"
docker exec "$container" createdb -U postgres "$test_db"
trap 'docker exec "$container" dropdb -U postgres "$test_db"' EXIT

docker exec -i "$container" psql -X -U postgres -d "$test_db" < upgrade.sql
docker exec "$container" psql -X -U postgres -d "$test_db" -v ON_ERROR_STOP=1 \
    -c 'CREATE EXTENSION vexdb_lite'
docker exec -i "$container" psql -X -U postgres -d "$test_db" < smoke.sql
docker exec -i "$container" psql -X -U postgres -d "$test_db" < weighted.sql
docker exec -i "$container" psql -X -U postgres -d "$test_db" < routing.sql
docker exec -i "$container" psql -X -U postgres -d "$test_db" < bm25_stats.sql
docker exec -i "$container" psql -X -U postgres -d "$test_db" < bounded.sql
docker exec -i "$container" psql -X -U postgres -d "$test_db" < budget_bound.sql
