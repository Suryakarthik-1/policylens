#!/usr/bin/env bash
# Fetch the eval corpus (not committed: insurer copyright) and verify checksums.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
grep -v '^#' sources.txt | while read -r name url; do
  [ -f "data/$name" ] || curl -sSfL -A "Mozilla/5.0" -o "data/$name" "$url"
done
sha256sum -c checksums.sha256
