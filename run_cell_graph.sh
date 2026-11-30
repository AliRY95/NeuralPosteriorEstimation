#!/usr/bin/env bash
# Train the cell-graph posterior for each seed, then compare it with the exact floor.
# Safe to start again at any time: finished steps are skipped and unfinished ones resume from the
# last completed epoch. Usage: ./run_cell_graph.sh [seed ...]      (default: seeds 1 2)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
python="../myEnv/bin/python"
root="artifacts/cell_graph"
mkdir -p "$root"
exec 9>"$root/lock"
flock -n 9 || { echo "another run is already active"; exit 1; }
[ "$#" -gt 0 ] || set -- 1 2
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in "$@"; do
    "$python" train_cell_graph.py train --seed "$seed" >>"$root/seed${seed}.log" 2>&1
    "$python" train_cell_graph.py evaluate >"$root/evaluation.log" 2>&1
done
echo "finished $(date)" >>"$root/evaluation.log"
