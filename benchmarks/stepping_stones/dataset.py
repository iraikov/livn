"""Ground-truth response datasets and their HDF5 storage."""

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, fields

import h5py
import numpy as np

from .stimulus import StimulusSet
from .substrate import BlockRecording, Substrate

FORMAT_VERSION = 1
_REQUIRED = ("X", "block", "train_mask", "z_gt")
_OPTIONAL = ("counts", "actions", "onsets")


def _frozen(a: np.ndarray | None) -> np.ndarray | None:
    if a is None:
        return None
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def dataset_id(substrate: Substrate, data_seed: int) -> str:
    """
    Id of the dataset of ``substrate`` under stimulus seed ``data_seed``:
    ``<substrate label>-d<data_seed>``.
    """
    return f"{substrate.label()}-d{int(data_seed)}"


@dataclass(frozen=True, eq=False)
class ResponseDataset:
    """The stimuli of one dataset and the substrate's responses to them.

    Arrays are copied and made read-only on construction.

    Attributes:
        X: Stimuli, shape ``(N, n)``.
        block: Recording block of each stimulus, shape ``(N,)``.
        train_mask: True for stimuli in training blocks.
        z_gt: Ground-truth static responses, shape ``(N, d)``: one value
            per response feature (per channel, or per channel and time
            window).
        counts: Binned spike counts around each stimulus, shape
            ``(N, bins, C)``, when the substrate records them.
        actions: Stimulation per bin around each stimulus, shape
            ``(N, bins, n)``.
        onsets: Bin index of each stimulus onset within its bins, shape
            ``(N,)``.
        header: Provenance: substrate, stimulus set, seeds and versions.
    """

    X: np.ndarray
    block: np.ndarray
    train_mask: np.ndarray
    z_gt: np.ndarray
    counts: np.ndarray | None = None
    actions: np.ndarray | None = None
    onsets: np.ndarray | None = None
    header: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in _REQUIRED + _OPTIONAL:
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        object.__setattr__(self, "header", json.loads(json.dumps(self.header)))
        n = len(self.X)
        for name in ("block", "train_mask", "z_gt"):
            if len(getattr(self, name)) != n:
                raise ValueError(
                    f"{name} has {len(getattr(self, name))} rows, X has {n}"
                )
        if self.train_mask.dtype != bool:
            raise ValueError("train_mask must be boolean")
        if set(self.block[self.train_mask]) & set(self.block[~self.train_mask]):
            raise ValueError("a block holds both training and test stimuli")

    @property
    def train_indices(self) -> np.ndarray:
        """Row indices of the training stimuli, in increasing order."""
        return np.flatnonzero(self.train_mask)

    @property
    def test_indices(self) -> np.ndarray:
        """Row indices of the test stimuli, in increasing order."""
        return np.flatnonzero(~self.train_mask)

    @property
    def dataset_id(self) -> str:
        return str(self.header.get("dataset_id", "dataset"))

    @classmethod
    def from_substrate(
        cls, substrate: Substrate, stimuli: StimulusSet, dataset_id: str | None = None
    ) -> "ResponseDataset":
        """
        Simulate every block of ``stimuli`` on ``substrate`` and collect the
        result.

        Args:
            substrate: Ground truth.
            stimuli: Stimuli, blocks and split.
            dataset_id: Id stored in the header; by default
                ``<kind>-d<stimulus seed>``.
        """
        if substrate.n_inputs != stimuli.n:
            raise ValueError(
                f"substrate takes {substrate.n_inputs} inputs, stimuli have {stimuli.n}"
            )
        recordings = [
            substrate.simulate(stimuli.X[stimuli.block_rows(b)], b)
            for b in range(stimuli.n_blocks)
        ]
        return cls.from_blocks(
            substrate.describe(),
            stimuli,
            recordings,
            dataset_id or f"{substrate.describe()['kind']}-d{stimuli.seed}",
        )

    @classmethod
    def from_blocks(
        cls,
        substrate_description: dict,
        stimuli: StimulusSet,
        recordings: Sequence[BlockRecording],
        dataset_id: str,
    ) -> "ResponseDataset":
        """
        Collect the recordings of every block of ``stimuli`` into a dataset.

        The recordings may come in any order, for example from parallel
        workers; each is placed by its block index. Binned counts, actions
        and onsets are kept when every block's recording has them.

        Args:
            substrate_description: ``describe()`` of the substrate that
                produced the recordings.
            stimuli: Stimuli, blocks and split.
            recordings: One recording per block.
            dataset_id: Id stored in the header.
        """
        by_block = {int(r.block): r for r in recordings}
        missing = sorted(set(range(stimuli.n_blocks)) - set(by_block))
        if missing:
            raise ValueError(f"recordings of blocks {missing} are missing")
        n_channels = by_block[0].z.shape[1]
        z = np.empty((stimuli.n_stimuli, n_channels))
        for b in range(stimuli.n_blocks):
            z[stimuli.block_rows(b)] = by_block[b].z
        # Time-resolved arrays are kept when every block has them.
        extra = {}
        for name in _OPTIONAL:
            parts = [getattr(by_block[b], name) for b in range(stimuli.n_blocks)]
            if all(p is not None for p in parts):
                extra[name] = np.concatenate([np.asarray(p) for p in parts])
        header = {
            "dataset_id": dataset_id,
            "substrate": substrate_description,
            "stimuli": stimuli.describe(),
        }
        return cls(
            X=stimuli.X,
            block=stimuli.block,
            train_mask=stimuli.train_mask,
            z_gt=z,
            header=header,
            **extra,
        )

    def save(self, path: str | os.PathLike) -> None:
        """Write the dataset to one HDF5 file at ``path``.

        The file is written under a temporary name and then renamed, so a
        reader never sees a partly written file under the final name.
        """
        path = os.fspath(path)
        tmp = f"{path}.tmp-{os.getpid()}"
        with h5py.File(tmp, "w") as f:
            f.attrs["format_version"] = FORMAT_VERSION
            f.attrs["header"] = json.dumps(self.header, sort_keys=True)
            for name in _REQUIRED + _OPTIONAL:
                value = getattr(self, name)
                if value is not None:
                    f.create_dataset(name, data=value)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ResponseDataset":
        """Read a dataset written by :meth:`save`."""
        with h5py.File(os.fspath(path), "r") as f:
            version = int(f.attrs["format_version"])
            if version != FORMAT_VERSION:
                raise ValueError(f"unsupported dataset format version {version}")
            arrays = {name: f[name][()] for name in _REQUIRED + _OPTIONAL if name in f}
            header = json.loads(f.attrs["header"])
        return cls(**arrays, header=header)

    @staticmethod
    def load_header(path: str | os.PathLike) -> dict:
        """
        The provenance header of a saved dataset, without its arrays.
        """
        with h5py.File(path, "r") as f:
            return json.loads(f.attrs["header"])

    def equals(self, other: "ResponseDataset") -> bool:
        """True when every array (with dtype and shape) and the header agree."""
        for fd in fields(self):
            a, b = getattr(self, fd.name), getattr(other, fd.name)
            if fd.name == "header":
                if a != b:
                    return False
            elif a is None or b is None:
                if a is not b:
                    return False
            elif a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                return False
        return True


VIEWS = ("single", "mean")


def repeat_view(dataset: ResponseDataset, view: str) -> ResponseDataset:
    """
    A dataset of one row per distinct stimulus, from a dataset whose
    stimuli are presented several times (``StimulusSet(repeats=...)``).

    The rows, blocks and split are those of the same stimulus set without
    repeats, so jobs set up without repeats accept the result.

    Args:
        dataset: A dataset with repeated stimuli.
        view: ``"single"`` keeps the first presentation of each stimulus, a
            single-trial dataset; ``"mean"`` averages the responses (and
            binned counts) over the presentations.

    Returns:
        The view, with ``{"repeats": ..., "view": ...}`` under ``derived``
        in its header.
    """
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, not {view!r}")
    stimuli = StimulusSet(**dataset.header["stimuli"])
    if stimuli.repeats < 2:
        raise ValueError("repeat_view needs a dataset with repeated stimuli")
    base = StimulusSet(**{**stimuli.describe(), "repeats": 1})
    first = np.flatnonzero(stimuli.repeat == 0)
    # The first pass presents the stimuli in their original order.
    assert np.array_equal(stimuli.stimulus_id[first], np.arange(base.n_stimuli))

    def per_stimulus(a: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return None
        if view == "single":
            return a[first]
        out = np.zeros((base.n_stimuli, *a.shape[1:]))
        np.add.at(out, stimuli.stimulus_id, a)
        return out / stimuli.repeats

    header = {
        **dataset.header,
        "stimuli": base.describe(),
        "derived": {
            **dataset.header.get("derived", {}),
            "repeats": stimuli.repeats,
            "view": view,
        },
    }
    return ResponseDataset(
        X=base.X,
        block=base.block,
        train_mask=base.train_mask,
        z_gt=per_stimulus(dataset.z_gt),
        counts=per_stimulus(dataset.counts),
        actions=None if dataset.actions is None else dataset.actions[first],
        onsets=None if dataset.onsets is None else dataset.onsets[first],
        header=header,
    )


def training_subset(dataset: ResponseDataset, n_train: int) -> ResponseDataset:
    """
    The dataset with only its first ``n_train`` training stimuli (whole
    blocks) and all its test stimuli, for learning curves.

    The header keeps the full stimulus set, so jobs set up for the full set
    accept the result, and records ``{"n_train": ...}`` under ``derived``.
    """
    rows = dataset.train_indices
    block_size = int(np.count_nonzero(dataset.block == dataset.block[0]))
    if n_train <= 0 or n_train > len(rows) or n_train % block_size:
        raise ValueError(
            f"n_train={n_train} must be a multiple of the block size "
            f"{block_size}, up to {len(rows)}"
        )
    keep = np.concatenate([rows[:n_train], dataset.test_indices])

    def take(a: np.ndarray | None) -> np.ndarray | None:
        return None if a is None else a[keep]

    header = {
        **dataset.header,
        "derived": {**dataset.header.get("derived", {}), "n_train": int(n_train)},
    }
    return ResponseDataset(
        X=dataset.X[keep],
        block=dataset.block[keep],
        train_mask=dataset.train_mask[keep],
        z_gt=dataset.z_gt[keep],
        counts=take(dataset.counts),
        actions=take(dataset.actions),
        onsets=take(dataset.onsets),
        header=header,
    )
