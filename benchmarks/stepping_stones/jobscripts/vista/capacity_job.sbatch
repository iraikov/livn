#!/bin/bash
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -t 08:00:00
#SBATCH -o capacity-%x.%j.out
#
# One configuration of the capacity experiments: simulate the dataset,
# fit the static surrogates, run the benchmark (rpl_job).
# For the repeated-stimulus configuration, the
# single-trial and mean views are then benchmarked separately; for e470,
# smaller training sets as well. Every step resumes from what is already in
# its run directory, so a job that hit its time limit is simply submitted
# again. Submit with submit_capacity.sh.
#
# Environment: SS_LIVN_THREADS, simulator threads per worker rank (default
# 9); SS_SMOKE=1 for tiny sizes; and the settings of env.sh. fit_job pins
# each worker rank to its own block of SS_LIVN_THREADS cores.

set -euo pipefail
config=${1:?usage: capacity_job.sbatch CONFIG}
here=${SS_HERE:-${SLURM_SUBMIT_DIR:-$(pwd)}/benchmarks/stepping_stones/jobscripts/vista}
# shellcheck disable=SC1091
source "$here/env.sh"
# shellcheck disable=SC1091
source "$here/capacity_configs.sh"
capacity_config "$config"
: "${SS_LIVN_THREADS:=9}"
suffix=""
[ "${SS_SMOKE:-0}" = 1 ] && suffix="-smoke"
root="$SS_RUNS/capacity$suffix"
run="$root/$config"
mkdir -p "$root"

log() { echo "[$(date '+%F %T')] $*"; }

# Each rank reports its host and the number of cores it may use, to check
# that the launcher did not bind the ranks to single cores; fit_job then
# pins the workers itself and logs their cores.
log "rank placement"
$SS_LAUNCH python -c "
import os, socket
from mpi4py import MPI
print('rank', MPI.COMM_WORLD.rank, 'of', MPI.COMM_WORLD.size, socket.gethostname(),
      len(os.sched_getaffinity(0)), 'cores', flush=True)
"

# fit_job (all phases) and rpl_job on one run directory.
benchmark() {
    local dir=$1
    shift
    log "fit_job: $dir"
    # shellcheck disable=SC2086
    $SS_LAUNCH python -m stepping_stones.fit_job --run-dir "$dir" $CFG_ARGS "$@" \
        --livn-threads "$SS_LIVN_THREADS" --pin-cores --log-level INFO
    log "rpl_job: $dir"
    # shellcheck disable=SC2086
    $SS_LAUNCH python -m stepping_stones.rpl_job --run-dir "$dir" $CAPACITY_RPL_ARGS \
        --log-level INFO
}

# A derived run directory, made once from the datasets of another.
derive() {
    local from=$1 to=$2
    shift 2
    if ! ls "$to"/data/*.h5 >/dev/null 2>&1; then
        log "derive $to"
        python -m stepping_stones.derive_dataset --from-run "$from" --to-run "$to" "$@"
    fi
}

if [ "$CFG_REPEATS" -gt 1 ]; then
    log "fit_job, data only: $run"
    # shellcheck disable=SC2086
    $SS_LAUNCH python -m stepping_stones.fit_job --run-dir "$run" $CFG_ARGS \
        --repeats "$CFG_REPEATS" --phases data \
        --livn-threads "$SS_LIVN_THREADS" --pin-cores --log-level INFO
    for view in single mean; do
        derive "$run" "$run-$view" --view "$view"
        benchmark "$run-$view"
    done
else
    benchmark "$run"
    if [ "$config" = e470 ]; then
        for n in $CAPACITY_LEARNING_CURVE; do
            derive "$run" "$run-n$n" --train-subset "$n"
            benchmark "$run-n$n"
        done
    fi
fi
log "done: $config"
