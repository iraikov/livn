#!/bin/bash
#SBATCH -J ss-setup
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o ss-setup.%j.out
#
# Setup of the stepping-stone jobs: builds their Python environment at
# SS_VENV, compiles livn's native library and runs the benchmark's tests.
# Running it again updates the environment in place.

set -euo pipefail
here=${SS_HERE:-${SLURM_SUBMIT_DIR:-$(pwd)}/benchmarks/stepping_stones/jobscripts/vista}
# env.sh activates the environment only once this script has made it.
export SS_SETUP=1
# shellcheck disable=SC1091
source "$here/env.sh"
set -x

# The marker keeps this script from installing into an environment that
# belongs to something else.
marker=$SS_VENV/.stepping-stones-venv
if [ -e "$SS_VENV" ] && [ ! -e "$marker" ]; then
    set +x
    echo "error: $SS_VENV exists but was not made by setup.sbatch;" \
        "set SS_VENV to a new path" >&2
    exit 1
fi
if [ ! -e "$marker" ]; then
    uv venv --python "${SS_PYTHON:-$(command -v python3)}" "$SS_VENV"
    touch "$marker"
fi

# livn's pyproject.toml has uv build mpi4py and h5py from source; they are
# built against the MPI and the parallel HDF5 of the loaded modules.
export CC=mpicc CXX=mpicxx HDF5_MPI=ON
if [ -n "${TACC_PHDF5_DIR:-}" ]; then
    export HDF5_DIR=${HDF5_DIR:-$TACC_PHDF5_DIR}
fi

# livn's own dependencies at the versions of uv.lock, then the packages of
# the benchmark. livn itself is not installed: env.sh puts the checkout on
# PYTHONPATH. The uv cache and the environment can be on different file
# systems, where uv copies instead of hardlinking.
export UV_LINK_MODE=copy
cd "$LIVN_SRC"
requirements=$SS_VENV/livn-requirements.txt
uv export --frozen --no-dev --no-emit-project --no-hashes --quiet \
    -o "$requirements"
uv pip install --python "$SS_VENV/bin/python" -r "$requirements" \
    mpi4py h5py distwq==2.0.0 threadpoolctl scikit-learn matplotlib \
    pytest pytest-timeout

# shellcheck disable=SC1091
source "$SS_VENV/bin/activate"
python -c "
import distwq, h5py, sklearn, threadpoolctl
from mpi4py import MPI
print('packages ok; h5py', h5py.version.version, 'parallel', h5py.get_config().mpi)
print(MPI.Get_library_version().splitlines()[0])
"

# Compile the native library once; later loads find it in the cache.
python -c "
from livn.backend.native import _lib
_lib.load()
print('livn native library', _lib.version(), _lib.loaded_path())
"

python -m pytest benchmarks/stepping_stones/tests -q -p no:cacheprovider
