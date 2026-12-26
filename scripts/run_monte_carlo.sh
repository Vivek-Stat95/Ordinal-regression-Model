#!/usr/bin/env bash
# Repeat the data generation and benchmark comparison for several seeds.
# usage: scripts/run_monte_carlo.sh "1 2 3" OUTDIR
set -e
cd "$(dirname "$0")/.."
for s in $1; do
  d="$2/seed_$s"; mkdir -p "$d"
  python3 scripts/01_generate_data.py --seed "$s" --out "$d/data" > /dev/null
  python3 scripts/03_benchmarks.py --data "$d/data" --out "$d" --top-screen 12 > "$d/log.txt" 2>&1
done
