#!/usr/bin/env bash
# Retest each downloaded local benchmark serially against the 1.8 extension.
set -uo pipefail
cd "$(dirname "$0")"
out=results/local-1.8
status="$out/status.tsv"
py=.venv/bin/python
mkdir -p "$out/logs"
if ! mkdir "$out/.running" 2>/dev/null; then
    echo "A 1.8 benchmark run already owns $out/.running" >&2
    exit 1
fi
trap 'rmdir "$out/.running"' EXIT
export TOKENIZERS_PARALLELISM=false
failed=0
if [ ! -s "$status" ]; then
    printf 'time\tsuite\tstate\n' > "$status"
fi

record() {
    printf '%s\t%s\t%s\n' "$(date '+%F %T %z')" "$1" "$2" >> "$status"
}

report() {
    "$py" summarize_all.py "$out" > "$out/summary.md.tmp" && mv "$out/summary.md.tmp" "$out/summary.md"
}

run() {
    local name=$1 expected=$2
    shift 2
    if [ -s "$expected" ]; then
        record "$name" reused
    else
        record "$name" running
        if "$@" >> "$out/logs/$name.log" 2>&1 && [ -s "$expected" ]; then
            record "$name" done
        else
            record "$name" failed
            failed=1
        fi
    fi
    if ! report; then
        record report failed
        failed=1
    fi
}

psql_db() {
    local database=$1
    shift
    docker exec vexdb-hybrid-pg18 psql -XAt -v ON_ERROR_STOP=1 -U postgres -d "$database" "$@"
}

prepare() {
    local source=$1 target=$2 exists version
    [[ "$source" =~ ^[a-z0-9_]+$ && "$target" =~ ^[a-z0-9_]+$ ]] || return 1
    exists=$(psql_db postgres -c "SELECT 1 FROM pg_database WHERE datname = '$target'") || return
    if [ "$exists" != 1 ]; then
        psql_db postgres -c "CREATE DATABASE $target WITH TEMPLATE $source STRATEGY FILE_COPY" || return
    fi
    version=$(psql_db "$target" -c "SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'") || return
    if [ "$version" != 1.8 ]; then
        psql_db "$target" -c "ALTER EXTENSION vexdb_lite UPDATE TO '1.8'" \
            -c 'ANALYZE vexdb_hybrid.bm25_term_stats' -c 'ANALYZE vexdb_hybrid.bm25_corpus_stats' || return
    fi
    [ "$(psql_db "$target" -c "SELECT extversion FROM pg_extension WHERE extname='vexdb_lite'")" = 1.8 ]
}

read_database() {
    "$py" -c 'import json, sys; print(json.load(open(sys.argv[1]))["database"])' "$1"
}

run_beir() {
    local group=$1 source target
    source=$(read_database "results/beir-local/$group/summary.json") || return
    target="vexdb_beir18_${group//-/_}"
    prepare "$source" "$target" &&
        "$py" beir_benchmark.py --datasets "$group" --database "$target" --output "$out/beir-local" \
        --timeout-ms "${BEIR_TIMEOUT_MS:-15000}"
}

reuse_18() {
    local source=$1 target=$2
    "$py" -c 'import json, sys; assert json.load(open(sys.argv[1]))["extension"] == "1.8"' "$source/summary.json" &&
        mkdir -p "$(dirname "$target")" && cp -R "$source" "$target"
}

run_miracl() {
    local subset=$1 source=$2 target=$3 directory="$out/miracl-$1-dev"
    if [ -d "$directory" ] && [ ! -s "$directory/summary.json" ]; then
        mv "$directory" "$directory.partial.$(date +%s)" || return
    fi
    prepare "$source" "$target" &&
        "$py" evaluate.py --subset "$subset" --split dev --database "$target" --output "$directory"
}

run_routing_10k() {
    prepare vexdb_miracl_10k vexdb_miracl_10k_stats18 &&
        "$py" evaluate_routing.py --subset 10k --database vexdb_miracl_10k_stats18 \
        --output "$out/routing-10k-dev-verified"
}

run beir-trec-covid "$out/beir-local/trec-covid/summary.json" \
    reuse_18 results/trec-stats18/trec-covid "$out/beir-local/trec-covid"
for group in nfcorpus arguana fiqa scidocs quora; do
    run "beir-$group" "$out/beir-local/$group/summary.json" run_beir "$group"
done

run routing-100k "$out/routing-100k-dev/summary.json" \
    reuse_18 results/miracl-100k-stats18 "$out/routing-100k-dev"
run routing-10k "$out/routing-10k-dev-verified/summary.json" run_routing_10k
run miracl-10k "$out/miracl-10k-dev/summary.json" \
    run_miracl 10k vexdb_miracl_10k vexdb_miracl_10k_stats18
run miracl-100k "$out/miracl-100k-dev/summary.json" \
    run_miracl 100k vexdb_miracl_selectivity vexdb_miracl_stats18

for entry in sift:sift-1m catalog:catalog-20k dbpedia:dbpedia-100k; do
    case_name=${entry%%:*}
    filename=${entry#*:}-local
    run "$filename" "$out/$filename.json" \
        "$py" vector_benchmark.py --dataset "$case_name" --versions 1.2 1.8 --output "$out/$filename.json"
done
if [ "$failed" -eq 0 ]; then
    record all done
else
    record all incomplete
fi
exit "$failed"
