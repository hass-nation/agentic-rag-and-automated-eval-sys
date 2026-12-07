#!/usr/bin/env bash
# Download the NVIDIA FY2024 Form 10-K used by configs/benchmark_cases.jsonl.
# The PDF is ~1 MB and is not committed (data/ is gitignored).
set -euo pipefail

URL="https://s201.q4cdn.com/141608511/files/doc_financials/2024/q4/1cbe8fe7-e08a-46e3-8dcc-b429fc06c1a4.pdf"
OUT="data/corpus/nvidia-10k-fy2024.pdf"

mkdir -p data/corpus
if [[ -f "$OUT" ]]; then
  echo "already present: $OUT"
  exit 0
fi

curl --fail --silent --show-error --location \
  --user-agent "fin-doc-intel/0.1 (research; contact hassan.ejaz.3190@gmail.com)" \
  --output "$OUT" "$URL"
echo "downloaded $OUT ($(wc -c < "$OUT") bytes)"
