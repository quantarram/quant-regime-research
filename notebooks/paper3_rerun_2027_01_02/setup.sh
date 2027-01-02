#!/bin/sh
# Rebuild the tables from scratch and re-run 2025.   usage: PY=python setup.sh <empty work folder>
set -e
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(git -C "$HERE" rev-parse --show-toplevel); W=$1
export PY=${PY:-python3}
mkdir -p "$W/code" "$W/rebuild"; W=$(cd "$W" && pwd)
git -C "$REPO" archive 56c97f50 notebooks/prior/files | tar -x -C "$W/code"
C="$W/code/notebooks/prior/files"
for d in full_std full_weak cut_std cut_weak; do mkdir -p "$W/rebuild/$d"; cp "$C"/*.py "$W/rebuild/$d/"; done
for d in full_std full_weak; do cp "$C/multiasset_prices.parquet" "$W/rebuild/$d/"; done
for d in cut_std cut_weak; do
  $PY -c "import sys,pandas as pd; p=pd.read_parquet(sys.argv[1]); p[p.index<='2024-12-31'].to_parquet(sys.argv[2])" "$C/multiasset_prices.parquet" "$W/rebuild/$d/multiasset_prices.parquet"
done
cp "$HERE/run.sh" "$HERE/driver.py" "$HERE/when.py" "$HERE/bench.py" "$W/rebuild/"
sh "$W/rebuild/run.sh" full_std standard & sh "$W/rebuild/run.sh" full_weak weak &
sh "$W/rebuild/run.sh" cut_std standard & sh "$W/rebuild/run.sh" cut_weak weak & wait
for t in full_std full_weak cut_std cut_weak; do cp "$W/rebuild/$t/joint_cpe_results.parquet" "$C/j_$t.parquet"; done
$PY "$W/rebuild/driver.py"; $PY "$W/rebuild/bench.py"; $PY "$W/rebuild/when.py"
