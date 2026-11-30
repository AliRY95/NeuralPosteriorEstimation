#!/usr/bin/env bash
# Train the summary and GNN posteriors for each seed, then evaluate them on the same test scenes.
# Safe to start again at any time: finished steps are skipped and unfinished ones resume from the
# last completed epoch. Usage: [VARIANT=without_speed] [NOISE=0.01] ./run_gnn_comparison.sh [seed ...]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
python="../myEnv/bin/python"
root="artifacts/gnn_comparison"
mkdir -p "$root"
exec 9>"$root/lock"
flock -n 9 || { echo "another run is already active"; exit 1; }
[ "$#" -gt 0 ] || set -- 1 2
variant="${VARIANT:-with_speed}"
noise="${NOISE:-0.01}"
tag="noise${noise}_${variant}"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
# One thread per simulation worker; the trainer sets its own thread count.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in "$@"; do
    for model in summary gnn; do
        "$python" train_gnn_comparison.py train --noise "$noise" --variant "$variant" \
            --model "$model" --seed "$seed" >>"$root/${tag}_${model}_seed${seed}.log" 2>&1
    done
    # Evaluate after every seed, so results exist before the last one finishes.
    "$python" train_gnn_comparison.py evaluate --noise "$noise" \
        --variant "$variant" >"$root/${tag}_evaluation.log" 2>&1
done
echo "finished $(date)" >>"$root/${tag}_evaluation.log"
