"""
A simulated neural culture as a ground-truth substrate.

:class:`LivnCulture` runs one of livn's predefined systems on its native
backend. Each stimulus sets the amplitudes of one monophasic current pulse on
two stimulation electrodes; the response is the number of spikes the
multielectrode array (MEA) detects on each electrode in each of a few time
windows after the pulse. Binned spike counts around every stimulus are kept
as well, for models that use the activity before the stimulus, and a dataset
can be given other response windows from them (:func:`derive_dataset`).

livn must be importable from a source checkout (``src`` on ``PYTHONPATH``),
and it is imported only when a culture is first simulated.
"""

import itertools
import json
import os
from functools import cached_property

import numpy as np

from .dataset import ResponseDataset
from .substrate import BlockRecording

# Window edges of the response, in ms after the pulse: the direct response,
# the rise and the peak of the network response, and its tail.
DEFAULT_RESPONSE_EDGES_MS = (0.0, 20.0, 50.0, 100.0, 300.0)


def _import_livn():
    """
    Import livn with its native backend selected.
    """
    os.environ.setdefault("LIVN_BACKEND", "native")
    import livn

    return livn


def response_edges(
    edges_ms: tuple[float, ...] | None, response_ms: float, bin_ms: float
) -> tuple[float, ...]:
    """
    Checked window edges of the response.

    Args:
        edges_ms: Increasing edges in ms after the pulse, each a multiple of
            ``bin_ms`` and none past ``response_ms``. ``None`` gives
            :data:`DEFAULT_RESPONSE_EDGES_MS` cut at ``response_ms``;
            ``(0, response_ms)`` gives one count per electrode.
        response_ms: Recorded time after the pulse.
        bin_ms: Width of the time bins.
    """
    if edges_ms is None:
        edges = [e for e in DEFAULT_RESPONSE_EDGES_MS if e < response_ms]
        edges.append(response_ms)
    else:
        edges = [float(e) for e in edges_ms]
    if len(edges) < 2 or any(b <= a for a, b in itertools.pairwise(edges)):
        raise ValueError(f"response edges {edges} must increase, with at least two")
    if edges[0] < 0 or edges[-1] > response_ms:
        raise ValueError(f"response edges {edges} must lie in [0, {response_ms}]")
    if any(e % bin_ms for e in edges):
        raise ValueError(f"response edges {edges} must be multiples of bin_ms={bin_ms}")
    return tuple(edges)


def windowed_response(
    counts: np.ndarray, onsets: np.ndarray, edges_ms: tuple[float, ...], bin_ms: float
) -> np.ndarray:
    """
    Spike counts per electrode in each response window.

    Args:
        counts: Binned counts, shape ``(N, bins, C)``.
        onsets: Bin index of each pulse, shape ``(N,)``.
        edges_ms: Window edges in ms after the pulse.
        bin_ms: Width of the bins.

    Returns:
        Shape ``(N, W * C)`` for ``W`` windows: all electrodes of the first
        window, then all of the second, and so on.
    """
    counts = np.asarray(counts)
    edges = [round(e / bin_ms) for e in edges_ms]
    out = np.empty((counts.shape[0], len(edges) - 1, counts.shape[2]))
    for i, onset in enumerate(np.asarray(onsets, dtype=int)):
        for w, (a, b) in enumerate(itertools.pairwise(edges)):
            out[i, w] = counts[i, onset + a : onset + b].sum(axis=0)
    return out.reshape(counts.shape[0], -1)


def derive_dataset(
    dataset: ResponseDataset, response_edges_ms: tuple[float, ...]
) -> ResponseDataset:
    """
    The same recording with responses in other time windows, computed from
    the binned counts, without simulating again.

    Args:
        dataset: A dataset of a :class:`LivnCulture`, with binned counts.
        response_edges_ms: Window edges of the new response.

    Returns:
        A dataset whose substrate description names the new windows, so a
        job set up with those windows accepts it.
    """
    substrate = dict(dataset.header.get("substrate", {}))
    if substrate.get("kind") != "LivnCulture" or dataset.counts is None:
        raise ValueError("derive_dataset needs a LivnCulture dataset with counts")
    edges = response_edges(
        response_edges_ms, substrate["response_ms"], substrate["bin_ms"]
    )
    substrate["response_edges_ms"] = list(edges)
    header = {**dataset.header, "substrate": substrate}
    return ResponseDataset(
        X=dataset.X,
        block=dataset.block,
        train_mask=dataset.train_mask,
        z_gt=windowed_response(
            dataset.counts, dataset.onsets, edges, substrate["bin_ms"]
        ),
        counts=dataset.counts,
        actions=dataset.actions,
        onsets=dataset.onsets,
        header=header,
    )


class LivnCulture:
    """
    One livn predefined system, stimulated through its MEA.

    Each block of stimuli is one continuous simulation. Every block starts
    from the same warmed-up network state and draws its background noise
    from its own stream, so a block's responses depend only on the culture
    seed and the block index, whichever process runs it. Within a block,
    stimulus ``i`` is delivered ``history_ms`` after the start of its period
    of ``history_ms + response_ms``, and the periods follow one another
    without gaps.

    Input ``x_k`` in [-1, 1] sets the amplitude of electrode ``k``'s pulse,
    ``polarity * (a_min + (x_k + 1) / 2 * (a_max - a_min))``.

    Args:
        system: Name of a livn predefined system, such as ``"E-470"``.
        seed: Seed of the system's background noise.
        electrodes: Ids of the stimulation electrodes, one per input.
        amplitude_range: Smallest and largest pulse amplitude, in uA.
        polarity: -1 for cathodic pulses, +1 for anodic ones.
        pulse_width: Pulse duration, in ms.
        history_ms: Time from the start of a period to the pulse.
        response_ms: Recorded time after the pulse.
        response_edges_ms: Edges of the response windows in ms after the
            pulse; ``None`` for the default windows (:func:`response_edges`).
        bin_ms: Width of the time bins of the kept counts.
        warmup_ms: Simulated time discarded before the warmed-up state is
            saved.
        dt: Simulation time step, in ms.
        stimulus_dt: Time step of the stimulus waveform, in ms.
        threads: Threads of the native simulator; ``None`` leaves livn's
            default (``LIVN_NATIVE_THREADS``). Results do not depend on it,
            so it is not part of :meth:`describe`.
    """

    def __init__(
        self,
        system: str = "E-470",
        seed: int = 0,
        electrodes: tuple[int, ...] = (77, 121),
        amplitude_range: tuple[float, float] = (5.0, 30.0),
        polarity: int = -1,
        pulse_width: float = 0.2,
        history_ms: float = 500.0,
        response_ms: float = 300.0,
        bin_ms: float = 10.0,
        warmup_ms: float = 1000.0,
        dt: float = 0.025,
        stimulus_dt: float = 0.05,
        threads: int | None = None,
        response_edges_ms: tuple[float, ...] | None = None,
    ) -> None:
        if polarity not in (-1, 1):
            raise ValueError(f"polarity must be -1 or 1, not {polarity}")
        for name, value in (("history_ms", history_ms), ("response_ms", response_ms)):
            if value % bin_ms:
                raise ValueError(f"{name}={value} is not a multiple of bin_ms={bin_ms}")
        self.system = str(system)
        self.seed = int(seed)
        self.electrodes = tuple(int(e) for e in electrodes)
        self.amplitude_range = (float(amplitude_range[0]), float(amplitude_range[1]))
        self.polarity = int(polarity)
        self.pulse_width = float(pulse_width)
        self.history_ms = float(history_ms)
        self.response_ms = float(response_ms)
        self.bin_ms = float(bin_ms)
        self.response_edges_ms = response_edges(
            response_edges_ms, self.response_ms, self.bin_ms
        )
        self.warmup_ms = float(warmup_ms)
        self.dt = float(dt)
        self.stimulus_dt = float(stimulus_dt)
        self.threads = None if threads is None else int(threads)
        self.n_inputs = len(self.electrodes)

    # The simulator and its warmed-up state are built on first use and kept,
    # so a worker that runs many blocks warms the network up only once.

    @cached_property
    def _env(self):
        livn = _import_livn()
        env = livn.make(self.system, seed=self.seed).record_spikes()
        if "native" not in type(env).__module__:
            raise RuntimeError(
                f"livn built a {type(env).__module__} environment; set "
                "LIVN_BACKEND=native before livn is imported"
            )
        if self.threads is not None:
            env.set_threads(self.threads)
        return env

    @cached_property
    def _warm_state(self):
        self._env.run(self.warmup_ms, dt=self.dt)
        return self._env.save_state()

    @cached_property
    def electrode_ids(self) -> list[int]:
        """
        Ids of all recording electrodes, in channel order, as the system's
        document lists them; read without building the simulator.
        """
        _import_livn()
        from livn.system import predefined_document

        with open(predefined_document(self.system)) as f:
            document = json.load(f)
        rows = document["system"]["kwargs"]["mea"]["electrode_coordinates"]
        return [int(row[0]) for row in rows]

    @property
    def n_channels(self) -> int:
        return len(self.electrode_ids)

    @cached_property
    def stimulation_channels(self) -> list[int]:
        """
        Channel indices of the stimulation electrodes.
        """
        ids = self.electrode_ids
        missing = [e for e in self.electrodes if e not in ids]
        if missing:
            raise ValueError(f"{self.system} has no electrodes {missing}")
        return [ids.index(e) for e in self.electrodes]

    @property
    def n_history_bins(self) -> int:
        return round(self.history_ms / self.bin_ms)

    @property
    def n_bins(self) -> int:
        return round((self.history_ms + self.response_ms) / self.bin_ms)

    def amplitudes(self, stimuli: np.ndarray) -> np.ndarray:
        """
        Signed pulse amplitudes in uA for ``stimuli``, one column per
        stimulation electrode.
        """
        x = np.asarray(stimuli, dtype=float)
        lo, hi = self.amplitude_range
        return self.polarity * (lo + (x + 1.0) / 2.0 * (hi - lo))

    def _check_field(self, amps: np.ndarray) -> None:
        # livn refuses extracellular fields above 1000 mV at any section;
        # check the strongest stimulus of the block before simulating it.
        reach = np.asarray(self._env.channel_reach())[self.stimulation_channels]
        peak = float(np.abs(amps @ reach).max())
        if peak >= 1000.0:
            raise ValueError(
                f"pulses up to {np.abs(amps).max():.1f} uA give a field of "
                f"{peak:.0f} mV, above livn's 1000 mV limit"
            )

    def simulate(self, stimuli: np.ndarray, block: int) -> BlockRecording:
        """
        Simulate one block of stimuli.

        Returns the response ``z`` (stimuli x (windows x electrodes); see
        :func:`windowed_response`), the binned counts of every period (stimuli x bins x electrodes), the actions
        (the signed amplitudes in the pulse's bin, zero elsewhere), and the
        bin index of each pulse.
        """
        from livn.policy import MonophasicPulsePolicy

        env = self._env
        if [int(c) for c in env.io.channel_ids] != self.electrode_ids:
            raise RuntimeError(
                f"{self.system}: the simulator's electrode order differs from "
                "its document's"
            )
        amps = self.amplitudes(stimuli)
        self._check_field(amps)
        period = self.history_ms + self.response_ms
        # Stream 0 drives the warm-up; block b uses stream b + 1.
        env.restore_state(self._warm_state, noise_stream=int(block) + 1)
        ids, times = [], []
        for i, a in enumerate(amps):
            policy = MonophasicPulsePolicy(
                n_channels=self.n_channels,
                channels=self.stimulation_channels,
                amplitude_uA=[float(v) for v in a],
                pulse_width=self.pulse_width,
                pulse_times=[self.history_ms],
                dt=self.stimulus_dt,
            )
            run = env.run(period, stimulus=policy)
            ids.append(np.asarray(run.spike_ids))
            # Spike times count from the start of each run; shift them to
            # the start of the block, so the dead time spans run boundaries.
            times.append(np.asarray(run.spike_times, dtype=float) + i * period)
        counts = self._binned_counts(
            np.concatenate(ids), np.concatenate(times), len(amps)
        )
        onsets = np.full(len(amps), self.n_history_bins)
        z = windowed_response(counts, onsets, self.response_edges_ms, self.bin_ms)
        actions = np.zeros((len(amps), self.n_bins, self.n_inputs))
        actions[:, self.n_history_bins, :] = amps
        return BlockRecording(
            block=int(block), z=z, counts=counts, actions=actions, onsets=onsets
        )

    def _binned_counts(
        self, spike_ids: np.ndarray, spike_times: np.ndarray, n_stimuli: int
    ) -> np.ndarray:
        """
        Spike counts per (stimulus, time bin, electrode) as the MEA detects
        them, after its dead time.
        """
        env = self._env
        mea = env.io.outputs
        _, channel_times = mea.channel_recording(
            env.active_neuron_coordinates(),
            spike_ids,
            spike_times,
            amplitude=env.recording_amplitudes(),
        )
        channel_times = mea.apply_dead_time(channel_times)
        edges = np.arange(n_stimuli * self.n_bins + 1) * self.bin_ms
        counts = np.zeros((n_stimuli * self.n_bins, self.n_channels), dtype=np.int32)
        for c, electrode in enumerate(self.electrode_ids):
            t = np.asarray(channel_times.get(electrode, []), dtype=float)
            counts[:, c] = np.histogram(t, bins=edges)[0]
        return counts.reshape(n_stimuli, self.n_bins, self.n_channels)

    def label(self) -> str:
        """
        ``<system>-s<seed>``, for example ``E-470-s0``.
        """
        return f"{self.system}-s{self.seed}"

    def describe(self) -> dict:
        """
        Constructor arguments (without ``threads``), kind and the version
        of the native simulator build, enough to rebuild the substrate.
        """
        _import_livn()
        from livn.backend.native import _lib

        return {
            "kind": "LivnCulture",
            "system": self.system,
            "seed": self.seed,
            "electrodes": list(self.electrodes),
            "electrode_ids": self.electrode_ids,
            "amplitude_range": list(self.amplitude_range),
            "polarity": self.polarity,
            "pulse_width": self.pulse_width,
            "history_ms": self.history_ms,
            "response_ms": self.response_ms,
            "response_edges_ms": list(self.response_edges_ms),
            "bin_ms": self.bin_ms,
            "warmup_ms": self.warmup_ms,
            "dt": self.dt,
            "stimulus_dt": self.stimulus_dt,
            "build": _lib.version(),
        }

    @classmethod
    def from_description(
        cls, description: dict, threads: int | None = None
    ) -> "LivnCulture":
        """
        Rebuild a culture from :meth:`describe`. Refuses a description made
        with another simulator build. A description without response windows
        has one count per electrode over the whole response time.
        """
        culture = cls(
            system=description["system"],
            seed=description["seed"],
            electrodes=tuple(description["electrodes"]),
            amplitude_range=tuple(description["amplitude_range"]),
            polarity=description["polarity"],
            pulse_width=description["pulse_width"],
            history_ms=description["history_ms"],
            response_ms=description["response_ms"],
            bin_ms=description["bin_ms"],
            warmup_ms=description["warmup_ms"],
            dt=description["dt"],
            stimulus_dt=description["stimulus_dt"],
            threads=threads,
            response_edges_ms=tuple(
                description.get("response_edges_ms", (0.0, description["response_ms"]))
            ),
        )
        build = culture.describe()["build"]
        if build != description["build"]:
            raise RuntimeError(
                f"this process loads livn build {build!r}, but the description "
                f"was made with {description['build']!r}"
            )
        return culture
