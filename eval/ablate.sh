#!/usr/bin/env bash
# Reproduce the README ablation tables. Requires api/.env with real keys and Postgres up.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p eval/results
run() { echo ">> $*"; python -u -m eval.run "$@" 2>&1 | grep -vE "Warning|warn\(|Loading weights" > "eval/results/log_$(echo "$*" | tr ' -' '__').txt"; echo "   exit ${PIPESTATUS[0]}"; }
for m in vector hybrid hybrid_rerank; do run --mode $m --retrieval-only; done
for c in 500 1200; do run --mode hybrid_rerank --chunk-tokens $c --retrieval-only; done
for m in vector hybrid hybrid_rerank; do run --mode $m; done
python -m eval.report --write
echo ALL_DONE
