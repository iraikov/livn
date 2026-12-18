# Stepping-stone jobs on TACC Vista

Scripts that run the capacity experiments on Vista: the capacity of
simulated cultures for several networks and stimulus encodings, a noise
ceiling from repeated stimuli, and a learning curve. Submit every script from the livn checkout
(`LIVN_SRC`, default `$HOME/model/livn`), on the branch that has
`benchmarks/stepping_stones`.

| File | Purpose |
|---|---|
| `env.sh` | modules, the Python environment, `PYTHONPATH`, the livn cache; sourced by the others |
| `setup.sbatch` | setup: the Python environment, the native library, the tests |
| `calibrate.sbatch` | throughput of process x thread layouts on one node |
| `capacity_configs.sh` | the configurations of the capacity experiments and their options |
| `capacity_job.sbatch` | one configuration from simulation to figures; resumable |
| `submit_capacity.sh` | submits one job per configuration |

## Steps

1. Environment, once, and again after a pull that changes livn's
   dependencies:

   ```bash
   sbatch benchmarks/stepping_stones/jobscripts/vista/setup.sbatch
   ```

   It makes a venv of its own at `SS_VENV` (default `$SCRATCH/venv-livn`)
   with the interpreter of the `python3_mpi` module, or updates it if it
   exists. Into it go livn's dependencies at the versions of `uv.lock`, and
   `mpi4py`, `h5py`, `distwq`, `scikit-learn`, `threadpoolctl`,
   `matplotlib`, `pytest` and `pytest-timeout`. livn's `pyproject.toml` has uv build `mpi4py`
   and `h5py` from source; the script builds them with `mpicc` against the
   Open MPI and parallel HDF5 modules. livn itself comes from the checkout,
   through `PYTHONPATH`. The script then compiles livn's native library
   into `$WORK/livn-cache` and runs the benchmark's tests. It refuses to
   install into an existing venv that it did not make, so a venv of another
   project is never changed.

2. Layout, once per node type:

   ```bash
   sbatch benchmarks/stepping_stones/jobscripts/vista/calibrate.sbatch
   ```

   The result (`$SS_RUNS/calibration-gg-<job>.json`, and the log) gives the
   throughput of each layout `PxT`: `P` simulations at once with `T` threads
   each, every one pinned to its own `T` cores, as the capacity jobs pin
   their workers. The layouts in `SS_UNPINNED` (default `16x9`) run once
   more without pinning. Each process times 4 stimulus periods of the
   capacity protocol (500 ms before and 300 ms after the pulse) with random
   amplitudes. On a gg node (144 cores in two NUMA nodes of 72), `24x6`
   gave the most throughput, about 2.2 simulated seconds per second, with
   `16x9` and `18x8` within 8%; fewer threads per process cost more core
   time, not less (`144x1` gave 0.9). Unpinned, `16x9` gave a quarter of
   its pinned throughput, and a single simulation spread over both NUMA
   nodes (`1x144`) was 20 times slower than one on 72 cores of one node.
   Choose `T` so that it divides the cores of a NUMA node, so no worker's
   block spans two.

3. Test run, a few minutes per configuration with tiny sizes; check the
   rank placement lines at the top of each log (every worker should have
   more than one core):

   ```bash
   SS_SMOKE=1 benchmarks/stepping_stones/jobscripts/vista/submit_capacity.sh e470 e470-repeats
   ```

4. The sweep, with the layout from step 2. The defaults, 25 ranks per node
   and 6 threads, give 24 workers of 6 cores and the controller; another
   layout `PxT` is `SS_WORKERS_PER_NODE=P+1 SS_LIVN_THREADS=T`, for example:

   ```bash
   SS_WORKERS_PER_NODE=17 SS_LIVN_THREADS=9 benchmarks/stepping_stones/jobscripts/vista/submit_capacity.sh
   ```

   A job that reaches its time limit is submitted again with the same
   command and continues where it stopped.

## Outputs

Under `$SS_RUNS/capacity/` (`capacity-smoke/` for smoke runs), one run directory per
configuration, each with its dataset, fitted surrogates, records, table and
figures:

| Run directory | Contents |
|---|---|
| `e470`, `ei470`, `e3i470` | the three 470-cell networks, 960 + 240 stimuli |
| `e470-amp5-15` | amplitudes of 5 to 15 uA instead of 5 to 30 |
| `e470-pair200`, `e470-pair600` | stimulation electrodes 200 and 600 um apart (default 400) |
| `e470-n240`, `e470-n480` | the first 240 and 480 training stimuli of `e470` |
| `e470-repeats` | 240 + 120 stimuli, each presented 10 times (data only) |
| `e470-repeats-single`, `e470-repeats-mean` | its first presentations, and its averages over presentations |

The single-trial and mean views of the repeated stimuli give the
single-trial and the mean-response capacity on the same stimuli.

## Settings

`env.sh` reads `LIVN_SRC`, `SS_VENV` (default `$SCRATCH/venv-livn`), `SS_RUNS`
(default `$SCRATCH/stepping_stones`), `SS_LAUNCH` (default
`mpirun --bind-to none`) and `LIVN_CACHE_DIR`. `submit_capacity.sh` reads
`SS_WORKERS_PER_NODE`, `SS_LIVN_THREADS`, `SS_NODES`, `SS_TIME` and
`SS_SMOKE`, and `setup.sbatch` reads `SS_PYTHON`, the interpreter of a new
venv; Slurm's own variables (for example `SBATCH_ACCOUNT`) apply as usual.
The first rank of each job is the controller of the task queue; the others
are workers.

Open MPI must not bind each rank to one core, since the simulation workers
run many threads; `env.sh` turns binding off, and the rank placement lines
show whether that worked (every rank should see all cores of its node). The
jobs start with Open MPI's `mpirun`, not TACC's `ibrun`: `ibrun` gives every
rank a fixed share of the cores (5 of 144 at 25 ranks), which Open MPI 5
refuses together with binding turned off, and which would leave too few
cores for blocks of 6. `fit_job --pin-cores` then pins the workers of each
node to consecutive blocks of `SS_LIVN_THREADS` cores, in rank order, and
logs each block; the controller stays unpinned. A worker whose block does
not fit stays unpinned with a warning; a block that spans two NUMA nodes is
used, also with a warning. On more than one node, every node gets
`SS_WORKERS_PER_NODE` ranks, so the nodes after the first have one worker
more than the first; set `SS_WORKERS_PER_NODE` to the number of workers
that fit (24 for `24x6`).

The scripts also run on a workstation for brief validation, with the
settings pointed at local paths and `SS_LAUNCH` set to an `mpirun` command,
under a memory cap:

```bash
LIVN_SRC=$PWD SS_VENV=$HOME/venv SS_RUNS=/tmp/ss SS_SMOKE=1 SS_LIVN_THREADS=4 \
SS_HERE=$PWD/benchmarks/stepping_stones/jobscripts/vista \
SS_LAUNCH="/usr/bin/mpirun.openmpi --bind-to none -x PYTHONPATH -x LIVN_BACKEND -n 3" \
systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
    bash benchmarks/stepping_stones/jobscripts/vista/capacity_job.sbatch e470
```
