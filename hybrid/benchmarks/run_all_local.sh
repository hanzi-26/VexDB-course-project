#!/usr/bin/env bash
# Run the existing local benchmark suites serially after any imports already in flight.
set -uo pipefail
cd "$(dirname "$0")"
out=results
status="$out/all-status.tsv"
mkdir -p "$out/logs"
if ! mkdir "$out/.all-running" 2>/dev/null; then
    echo "Another complete benchmark run owns $out/.all-running" >&2
    exit 1
fi
trap 'rmdir "$out/.all-running"' EXIT
export TOKENIZERS_PARALLELISM=false
py=.venv/bin/python
failed=0
if [ ! -s "$status" ]; then
    printf 'time\tsuite\tstate\n' > "$status"
fi

record() {
    printf '%s\t%s\t%s\n' "$(date '+%F %T %z')" "$1" "$2" >> "$status"
}

run() {
    local name="$1"
    local expected="$2"
    shift 2
    if [ -s "$expected" ]; then
        record "$name" reused
        return
    fi
    record "$name" running
    if "$@" > "$out/logs/$name.log" 2>&1 && [ -s "$expected" ]; then
        record "$name" done
    else
        record "$name" failed
        failed=1
    fi
}

for active_pid in "$@"; do
    record "pid-$active_pid" waiting
    while kill -0 "$active_pid" 2>/dev/null; do sleep 15; done
    record "pid-$active_pid" exited
done

for group in nfcorpus arguana fiqa scidocs trec-covid quora; do
    run "beir-$group" "$out/beir-local/$group/summary.json" \
        "$py" beir_benchmark.py --datasets "$group" --output "$out/beir-local"
done
for case in sift catalog dbpedia; do
    case "$case" in
        sift) filename=sift-1m-local ;;
        catalog) filename=catalog-20k-local ;;
        dbpedia) filename=dbpedia-100k-local ;;
    esac
    run "$filename" "$out/$filename.json" \
        "$py" vector_benchmark.py --dataset "$case" --output "$out/$filename.json"
done

# If an earlier run was stopped during scoring, preserve its partial files.
if [ -d "$out/miracl-100k-dev" ] && [ ! -s "$out/miracl-100k-dev/summary.json" ]; then
    mv "$out/miracl-100k-dev" "$out/miracl-100k-dev.partial.$(date +%s)"
fi
run miracl-100k "$out/miracl-100k-dev/summary.json" \
    "$py" evaluate.py --subset 100k --split dev --output "$out/miracl-100k-dev"
run routing-100k "$out/routing-100k-dev/summary.json" \
    "$py" evaluate_routing.py --subset 100k --output "$out/routing-100k-dev"
"$py" summarize_all.py "$out" > "$out/all-summary.md"
if [ "$failed" -eq 0 ]; then
    record all done
else
    record all incomplete
fi
exit "$failed"
