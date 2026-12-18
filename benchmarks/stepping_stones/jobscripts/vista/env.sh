# Environment of the stepping-stone jobs on TACC Vista;
# sourced by every Vista job script.

if command -v module >/dev/null 2>&1; then
    module load gcc/13.2.0 openmpi/5.0.5 phdf5/1.14.4 python3_mpi/3.11.8 cuda/12.5
    # Nodes without a GPU have no libcuda, so Open MPI's CUDA components
    # cannot load there; hide only those load errors (Open MPI 5 syntax).
    if [ ! -e /dev/nvidia0 ]; then
        export OMPI_MCA_mca_base_component_show_load_errors=^accelerator/cuda,rcache/gpusm,rcache/rgpusm,btl/smcuda
    fi
fi

# Checkout of livn on the branch that has benchmarks/stepping_stones.
: "${LIVN_SRC:=$HOME/model/livn}"
# Python environment of these jobs, made by setup.sbatch.
: "${SS_VENV:=$SCRATCH/venv-livn}"
# Parent directory of the run directories.
: "${SS_RUNS:=$SCRATCH/stepping_stones}"
# Launcher of the parallel jobs. Open MPI's mpirun takes the rank count
# from Slurm. TACC's ibrun is not used: it gives every rank a fixed share
# of the cores, which Open MPI 5 refuses together with binding turned off.
: "${SS_LAUNCH:=mpirun --bind-to none}"

if [ -f "$SS_VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$SS_VENV/bin/activate"
elif [ -z "${SS_SETUP:-}" ]; then
    echo "error: no Python environment at $SS_VENV; run setup.sbatch first" >&2
    return 1
fi

# livn from the checkout comes first, ahead of any copy in the environment.
export PYTHONPATH="$LIVN_SRC/benchmarks:$LIVN_SRC/src${PYTHONPATH:+:$PYTHONPATH}"
export LIVN_BACKEND=native
# The native library is compiled once, by setup.sbatch, into this cache, so
# ranks never compile it at the same time.
if [ -n "${WORK:-}" ]; then
    export LIVN_CACHE_DIR="${LIVN_CACHE_DIR:-$WORK/livn-cache}"
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
# Simulation workers run many threads, so Open MPI must not bind each rank to
# a single core (the first variable for Open MPI 4, the second for 5).
export OMPI_MCA_hwloc_base_binding_policy=none
export PRTE_MCA_hwloc_default_binding_policy=none
