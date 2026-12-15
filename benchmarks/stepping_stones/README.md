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
| `stimulus.py` | `StimulusSet`: stimuli on `[-1, 1]^n`, recording blocks, train/test split |
| `dataset.py` | `ResponseDataset`, stored as one HDF5 file |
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
| `fit_job.py` | job A: datasets and surrogate fits, in parallel |
| `rpl_job.py` | job B: readouts and RPL on every fitted surrogate, in parallel |
| `plots.py` | figures and the summary table, drawn from the records |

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

Job A writes the datasets and fits the surrogates; job B runs the readouts and the
RPL loop on what job A wrote. Both run on distwq: rank 0 is the controller, every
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
