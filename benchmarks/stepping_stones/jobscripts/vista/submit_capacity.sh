#!/bin/bash
# Submit the capacity experiments on Vista: one job per configuration
# (default: all in capacity_configs.sh). Run from the livn checkout:
#
#   benchmarks/stepping_stones/jobscripts/vista/submit_capacity.sh               # every configuration
#   benchmarks/stepping_stones/jobscripts/vista/submit_capacity.sh e470 ei470    # some of them
#   SS_SMOKE=1 benchmarks/stepping_stones/jobscripts/vista/submit_capacity.sh e470 e470-repeats
#
# The layout comes from the calibration (calibrate.sbatch):
# SS_WORKERS_PER_NODE ranks per node (the first rank of the job is the
# controller) with SS_LIVN_THREADS simulator threads each, on SS_NODES nodes.
# The default, 25 ranks of 6 threads, gives 24 workers on the 144 cores of a
# gg node. On more than one node every node gets that many ranks, so the
# nodes after the first have one worker more than fits; use 24 there.
# Slurm's own variables apply as usual, for example SBATCH_ACCOUNT.

set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$here/capacity_configs.sh"
: "${SS_WORKERS_PER_NODE:=25}"
: "${SS_LIVN_THREADS:=6}"
: "${SS_NODES:=1}"
: "${SS_TIME:=08:00:00}"
if [ "${SS_SMOKE:-0}" = 1 ]; then
    SS_TIME=00:30:00
fi

configs=${*:-$CAPACITY_CONFIGS}
for c in $configs; do
    capacity_config "$c" >/dev/null
    sbatch -J "$c" -N "$SS_NODES" --ntasks-per-node="$SS_WORKERS_PER_NODE" \
        -t "$SS_TIME" \
        --export=ALL,SS_LIVN_THREADS="$SS_LIVN_THREADS",SS_SMOKE="${SS_SMOKE:-0}" \
        "$here/capacity_job.sbatch" "$c"
done
