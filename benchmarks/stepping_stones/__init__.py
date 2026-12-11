"""Stepping-stone benchmark of surrogate models of simulated neural cultures.

The package measures how much of a ground-truth substrate's linear readout
capacity a surrogate model keeps, and how much residual correction a policy
built on the surrogate needs (residual policy learning).
"""

from .dataset import ResponseDataset
from .readout import Readout, ReadoutResult, ReducedRankReadout
from .records import RecordLog
from .rpl import LambdaTracker, ResidualPolicy, RPLEvaluator, RPLRecord
from .stimulus import StimulusSet
from .substrate import BlockRecording, RandomMLPSubstrate, Substrate
from .targets import (
    LEVELS,
    BasisTargets,
    CapacitySpectrum,
    LinearTargets,
    MultiTarget,
    NamedTargets,
    TargetSpec,
    family,
    level_specs,
)
from .validation import BlockKFold, FoldResult, Selection, select

__all__ = [
    "LEVELS",
    "BasisTargets",
    "BlockKFold",
    "BlockRecording",
    "CapacitySpectrum",
    "FoldResult",
    "LambdaTracker",
    "LinearTargets",
    "MultiTarget",
    "NamedTargets",
    "RPLEvaluator",
    "RPLRecord",
    "RandomMLPSubstrate",
    "Readout",
    "ReadoutResult",
    "RecordLog",
    "ReducedRankReadout",
    "ResidualPolicy",
    "ResponseDataset",
    "Selection",
    "StimulusSet",
    "Substrate",
    "TargetSpec",
    "family",
    "level_specs",
    "select",
]
