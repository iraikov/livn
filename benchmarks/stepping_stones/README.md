# stepping_stones

Benchmarks of surrogate models of simulated neural cultures, arranged
as "stepping stones" towards one question: can a linear readout of a
culture's responses approximate any function of its stimulus
(universal approximation), and does a surrogate model of the culture's
response keep that ability?

That question cannot be tested directly, for two reasons:

- Universal approximation is a claim about every function, and a finite experiment can test only finitely many functions.
- A culture with N recording channels has finite capacity: the readout R^2 summed over
  any orthonormal set of targets cannot exceed N (Dambre et al.,  
  "Information Processing Capacity of Dynamical Systems",
  Scientific Reports, 2012).
  
Thus the stepping stones benchmark asks a set of smaller questions,
from linear targets up to a complete polynomial basis. Each question
can be quantified, and each is needed for the next. The last level,
CS, uses a complete orthonormal basis, so its capacity per degree
shows how far up in nonlinearity the responses reach, and where
approximation stops. No finite benchmark can show that a neural
network is a universal approximator. It can show where it stops being
one.

At every level, a ridge readout measures how much of each target is
contained in the ground truth (e.g. the culture's response), and how
much is contained in the surrogate's responses (the retention
ratio). A residual policy learning (RPL) loop then measures how much
correction the surrogate readout's prediction still needs.

## Layout

| Module | Contents |
|---|---|
| `seeds.py` | independent random streams, `SeedSequence(seed, spawn_key=key)` |
| `substrate.py` | `Substrate` protocol, `BlockRecording`, `RandomMLPSubstrate` (tests and development only) |
| `livn_culture.py` | `LivnCulture`: a livn predefined system stimulated through its MEA; windowed responses and `derive_dataset` |
| `stimulus.py` | `StimulusSet`: stimuli on `[-1, 1]^n`, recording blocks, train/test split, optional repeats |
| `dataset.py` | `ResponseDataset`, stored as one HDF5 file; views of repeated stimuli, training subsets |
| `targets.py` | `TargetSpec` and the families of levels 2, 3, 4, 5 and CS |
| `readout.py` | `Readout`, `ReducedRankReadout`, `ReadoutResult` |
| `validation.py` | `BlockKFold`, `FoldResult`, `Selection`, `select()` |
| `surrogates/` | `Surrogate` protocol, registry, `RidgeStatic`, `MLPStatic` |
| `responses.py` | `cross_fit()`: in-sample and cross-fitted surrogate responses |
| `rpl.py` | `ResidualPolicy`, `LambdaTracker`, `RPLEvaluator`, `RPLRecord` |
| `records.py` | `RecordLog`, JSON lines with resume by key |
| `driver.py` | serial driver |
| `run_directory.py` | `RunDirectory`: the files of a run, written atomically, and the settings check |
| `task_queue.py` | `TaskQueue`, `TaskBudget`: the controller's submission loop for distwq tasks |
| `tasks.py` | distwq task functions: `simulate_block`, `fit_fold`, `refit`, `rpl_eval` |
| `fit_job.py` | datasets and surrogate fits, in parallel |
| `rpl_job.py` | readouts and RPL on every fitted surrogate, in parallel |
| `derive_dataset.py` | derives datasets into a new run: other response windows, views of repeated stimuli, training subsets |
| `calibrate.py` | throughput of livn simulations for layouts of processes x threads |
| `vista/` | Slurm scripts for TACC Vista (see `vista/README.md`) |
| `plots.py` | figures and the summary table, drawn from the records |
| `example_plots.py` | example inputs and responses: ground truth next to each surrogate |

## Levels

| Level | Question | Family | Targets |
|---|---|---|---|
| 2 | Can the stimulus itself be read out linearly? | `linear` | 3 random linear projections |
| 3 | Can fixed bases of rising frequency or degree be read out? | `basis` | 5 Fourier plane-wave, 5 Legendre and 5 Gaussian RBF signals |
| 4 | Can named nonlinear functions be read out, including ones chosen to be hard? | `named` | 5 standard and 5 adversarial named functions |
| 5 | Can several functions be read out at once through one shared readout of rank 3? | `multi` | the 5 standard functions |
| CS | How is capacity spread over polynomial degree 1 to `D`? | `capacity` | normalized Legendre products of total degree 1 to `D` (44 for `D = 8`) |

Level 1 of the original design, reconstructing a time-varying input signal, is not part
of this package.

## Metrics

- Targets and responses are standardized on the training rows; each representation
  gets its own ridge penalty, chosen on block-grouped folds of the training rows.
- The residual network of each output reads only that output's base prediction.
- Every task runs two controls: a zero base prediction and a shuffled one.
- The offloading integral is divided by that of a perfect base policy, so it lies in
  `[0, 1]`. The correction size in the multiplier update is bounded below by
  `kl_floor` (default 0.01, in units of the target variance).
- Tasks whose ground-truth R^2 is below `feasibility_cutoff` (default 0.1) are flagged.
- The primary metrics are capped at the ground truth. Capped retention is at most 1.
  The capped integral credits the corrected R^2 only up to the ground-truth readout's
  R^2, and charges only the part of the correction needed to reach that level. So a
  surrogate identical to the ground truth scores 1, and no surrogate scores more. The
  raw retention and integral are kept in every record.

## Running

```bash
export PYTHONPATH=benchmarks
python -m pytest benchmarks/stepping_stones/tests -q
python -m stepping_stones.driver --run-dir RUN --levels 2 3 4 5 CS --cs-degree 8
```

The driver writes `RUN/data/<dataset>.h5` and appends to `RUN/rpl/records.jsonl`; a
second invocation skips every task already logged. It then writes the table
`RUN/rpl/records.csv` and the figures in `RUN/figures/` from every logged record
(`--no-plots` skips both). To redraw them alone:

```bash
python -m stepping_stones.plots --run-dir RUN
```

For each dataset, response variant and level, the figures show:
- the readout R^2 of the ground truth and of each surrogate per target, with the
  retention ratio below it;
- the normalized offloading integral per task;
- for Levels 2, 4 and 5, the multiplier over episodes;
- for Level CS, the capacity per polynomial degree and the fraction of it each
  surrogate keeps.

A summary figure gives the mean retention and integral per level. In retention bars,
the solid part is the capped value and a hatched part above it is the raw excess.

## Parallel jobs

`fit_job` writes the datasets and fits the surrogates; `rpl_job` runs the readouts
and the RPL loop on what `fit_job` wrote. Both run on distwq: rank 0 is the controller, every
other rank is a worker. Launch them with the Open MPI launcher:

```bash
export PYTHONPATH=$PWD/benchmarks
/usr/bin/mpirun.openmpi -x PYTHONPATH -n 5 python -m stepping_stones.fit_job --run-dir RUN
/usr/bin/mpirun.openmpi -x PYTHONPATH -n 5 python -m stepping_stones.rpl_job --run-dir RUN
```

Both jobs keep everything they finish on disk as soon as it is finished: dataset
blocks, fold results, refitted responses and records. A job that is stopped or
killed continues where it left off when submitted again, and a finished job
submitted again does nothing. `--max-tasks N` stops a job cleanly after N tasks.
A run directory remembers each job's settings in `run.json`; a job started on it
with other settings is refused.

Every rank limits its BLAS threads to `--threads` (default 1). The records of
`MLPStatic` change in the sixth decimal with the thread count, so serial and parallel
runs agree exactly only at the same count.

Tests of the jobs across ranks (each must pass at 3 and 5 ranks), and of a run killed
with SIGKILL and resumed:

```bash
/usr/bin/mpirun.openmpi -x PYTHONPATH -n 3 python -m pytest \
    benchmarks/stepping_stones/tests/test_mpi_jobs.py
SS_MPI_LAUNCH=1 python -m pytest benchmarks/stepping_stones/tests/test_kill_resume.py
```

## Simulated cultures (livn)

`LivnCulture` runs one of livn's predefined systems (default `E-470`) on its native
backend. Inputs `x_0` and `x_1` set the amplitudes of one monophasic pulse on two
stimulation electrodes (default 77 and 121; cathodic, 5 to 30 uA, 0.2 ms). The
response is the spike count each MEA electrode detects in each of a few time windows
after the pulse (`--response-edges`, default 0, 20, 50, 100 and 300 ms: 4 windows x 24
electrodes = 96 values for `E-470`; `0 300` gives one count per electrode). Much of
what the culture computes is in spike timing: on `E-470`, the windowed response holds
about four times the capacity of the total count. Binned counts (10 ms) of the whole
period, including the 500 ms before the pulse, are kept in the dataset. Each block is one continuous simulation
from a shared warmed-up state with its own noise stream, so blocks reproduce exactly
in any process.

livn must come from its source checkout, with the native backend selected; the first
run compiles the native library:

```bash
export PYTHONPATH=$PWD/benchmarks:$PWD/src LIVN_BACKEND=native
/usr/bin/mpirun.openmpi --bind-to none -x PYTHONPATH -x LIVN_BACKEND \
    -n 2 python -m stepping_stones.fit_job --run-dir RUN --substrate livn \
    --n-train 240 --n-test 120 --block-size 30 --livn-threads 8
```

E-470 costs about 65 s of wall time per simulated second on one thread and 17 s on
eight threads of one process. Results do not depend on the thread count. Separate
simulations in separate processes slow each other down: on an 8-core workstation,
eight one-thread workers run at about 330 s per simulated second each, so few workers
with several threads each give the most throughput there. The short protocol above
(360 stimuli of 0.8 s) takes about 80 minutes with one eight-thread worker. The tests
of `LivnCulture` that simulate run only when livn's checkout is on `PYTHONPATH`.

With `--repeats R`, `fit_job` presents every stimulus `R` times (in passes, each in its
own order) to measure trial-to-trial variation; such a dataset is not fitted directly
(repeats of one stimulus would fall in different folds), but through its views:
`derive_dataset --view single` (first presentations) and `--view mean` (averages over
presentations). `--train-subset N` keeps the first `N` training stimuli, for learning
curves. Long runs belong on Vista (`vista/README.md`).

Since the binned counts are kept, a dataset can be given other response windows
without simulating again. `derive_dataset` writes the recomputed datasets into a new
run directory; `fit_job` started there with the same culture options and the same
`--response-edges` finds them and only fits the surrogates (it refuses a dataset made
with other settings):

```bash
python -m stepping_stones.derive_dataset --from-run RUN --to-run RUN2 \
    --response-edges 0 20 50 100 300
python -m stepping_stones.fit_job --run-dir RUN2 --substrate livn \
    --n-train 240 --n-test 120 --block-size 30 --response-edges 0 20 50 100 300
```

`rpl_job` and `python -m stepping_stones.plots` also draw example figures for every
dataset: response maps over the stimulus plane (for spike counts, with a row of the
ground truth smoothed over the plane, since single trials are noisy), response
vectors of four example stimuli, surrogate against ground truth, and (for cultures)
the binned activity around the stimuli.
