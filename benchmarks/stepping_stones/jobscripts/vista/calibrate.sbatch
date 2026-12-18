#!/bin/bash
#SBATCH -J ss-calibrate
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o ss-calibrate.%j.out
#
# Measure the throughput of livn simulations under several layouts of
# processes x threads on one node, to choose SS_WORKERS_PER_NODE and
# SS_LIVN_THREADS for the capacity jobs. Each process is pinned to its own
# cores, as the capacity jobs pin their workers; SS_UNPINNED lists layouts
# to run once more without pinning (default 16x9). On a gh node, pass
# layouts that fit its 72 cores, for example:
#
#   sbatch benchmarks/stepping_stones/jobscripts/vista/calibrate.sbatch
#   SS_UNPINNED=8x9 sbatch -p gh benchmarks/stepping_stones/jobscripts/vista/calibrate.sbatch 4x18 8x9 12x6 18x4

set -euo pipefail
here=${SLURM_SUBMIT_DIR:-$(pwd)}/benchmarks/stepping_stones/jobscripts/vista
# shellcheck disable=SC1091
source "$here/env.sh"

layouts=${*:-8x18 12x12 16x9 18x8 24x6 36x4 48x3 72x2 144x1}
unpinned=${SS_UNPINNED-16x9}
mkdir -p "$SS_RUNS"
# shellcheck disable=SC2086
python -m stepping_stones.calibrate --layouts $layouts --unpinned $unpinned \
    --stimuli 4 \
    --out "$SS_RUNS/calibration-${SLURM_JOB_PARTITION:-local}-${SLURM_JOB_ID:-0}.json"
