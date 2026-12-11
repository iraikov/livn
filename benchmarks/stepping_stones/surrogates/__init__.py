"""Surrogate models of a substrate's static response."""

from .base import REGISTRY, FitResult, Surrogate, get, register
from .static import MLPStatic, RidgeStatic

__all__ = [
    "REGISTRY",
    "FitResult",
    "MLPStatic",
    "RidgeStatic",
    "Surrogate",
    "get",
    "register",
]
