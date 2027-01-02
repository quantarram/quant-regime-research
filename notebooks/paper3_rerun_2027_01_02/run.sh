#!/bin/sh
# usage: run.sh folder confidence   (folder sits beside this script and holds the engines and a price file)
PY=${PY:-python3}
cd "$(dirname "$0")/$1" || exit 1
export MIN_CONFIDENCE=$2 N_WORKERS=${N_WORKERS:-4}
$PY cpe_engine_parallel.py > pairwise.log 2>&1 || { echo "$1 pairwise FAILED"; tail -5 pairwise.log; exit 1; }
$PY joint_cpe_engine.py > joint.log 2>&1 || { echo "$1 joint FAILED"; tail -5 joint.log; exit 1; }
echo "$1 done"
