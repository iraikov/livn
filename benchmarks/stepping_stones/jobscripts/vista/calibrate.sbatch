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
# SS_LIVN_THREADS for the capacity jobs. On a gh node, pass layouts that fit its
# 72 cores, for example:
#
#   sbatch benchmarks/stepping_stones/jobscripts/jobscripts/vista/calibrate.sbatch
#   sbatch -p gh benchmarks/stepping_stones/jobscripts/jobscripts/vista/calibrate.sbatch 1x72 2x36 4x18 8x9

set -euo pipefail
here=${SLURM_SUBMIT_DIR:-$(pwd)}/benchmarks/stepping_stones/jobscripts/vista
# shellcheck disable=SC1091
source "$here/env.sh"

layouts=${*:-1x144 1x72 2x72 4x36 8x18 16x9 36x4}
mkdir -p "$SS_RUNS"
# shellcheck disable=SC2086
python -m stepping_stones.calibrate --layouts $layouts --stimuli 2 \
    --out "$SS_RUNS/calibration-${SLURM_JOB_PARTITION:-local}-${SLURM_JOB_ID:-0}.json"
