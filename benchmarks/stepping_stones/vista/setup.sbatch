#!/bin/bash
#SBATCH -J ss-setup
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o ss-setup.%j.out
#
# One-time setup of the stepping-stone jobs on Vista, run after
# docs/installation/tacc/sync_venv.sh: adds the packages the benchmark needs
# to the environment, compiles livn's native library into LIVN_CACHE_DIR, and
# runs the benchmark's tests.
#
#   sbatch benchmarks/stepping_stones/vista/setup.sbatch

set -euo pipefail
here=${SLURM_SUBMIT_DIR:-$(pwd)}/benchmarks/stepping_stones/vista
# shellcheck disable=SC1091
source "$here/env.sh"
set -x

if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$SS_VENV/bin/python" \
        distwq==2.0.0 threadpoolctl scikit-learn matplotlib h5py pytest
else
    python -m pip install distwq==2.0.0 threadpoolctl scikit-learn matplotlib h5py pytest
fi
python -c "import mpi4py, distwq, sklearn, h5py, threadpoolctl; print('packages ok')"

# Compile the native library once; later loads find it in the cache.
python -c "
from livn.backend.native import _lib
_lib.load()
print('livn native library', _lib.version(), _lib.loaded_path())
"

cd "$LIVN_SRC"
python -m pytest benchmarks/stepping_stones/tests -q -p no:cacheprovider
