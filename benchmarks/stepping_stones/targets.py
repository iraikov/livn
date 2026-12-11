"""Benchmark target functions, grouped into families, one family per level.

A target is a :class:`TargetSpec`: a frozen record of its family, its name and
every number that defines it. Its values on a stimulus array follow from the
spec alone. Random parameters are drawn once, in ``specs(seed)``, from a stream
keyed by the level and the target index, so they never depend on run order.

Levels: 2 linear projections, 3 basis-function signals, 4 named nonlinear
functions, 5 the standard named functions read out together, and CS the
capacity spectrum of normalized Legendre products.
"""

import itertools
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.polynomial import legendre

from . import seeds


def _freeze(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, list | tuple):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass(frozen=True)
class TargetSpec:
    """One target function, fully specified by plain values.

    Attributes:
        family: Name of the target family that evaluates it.
        name: Name of the target, unique within its family.
        params: ``(key, value)`` pairs with values made of nested tuples of
            numbers and strings, so the spec is hashable and picklable.
    """

    family: str
    name: str
    params: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def make(cls, family: str, name: str, **params: Any) -> "TargetSpec":
        return cls(
            family, name, tuple(sorted((k, _freeze(v)) for k, v in params.items()))
        )

    def param(self, key: str) -> Any:
        for k, v in self.params:
            if k == key:
                return v
        raise KeyError(f"{self.family}/{self.name} has no parameter {key!r}")

    def array(self, key: str) -> np.ndarray:
        return np.asarray(self.param(key), dtype=float)

    @property
    def level(self) -> str:
        return family(self.family).level

    @property
    def key(self) -> tuple[str, str]:
        return (self.family, self.name)

    @property
    def n_outputs(self) -> int:
        return family(self.family).n_outputs(self)

    def output_names(self) -> tuple[str, ...]:
        return family(self.family).output_names(self)

    def values(self, X: np.ndarray) -> np.ndarray:
        """Target values at the stimuli ``X``: shape ``(N,)``, or ``(N, K)``."""
        return family(self.family).values(self, np.asarray(X, dtype=float))


class TargetFamily(Protocol):
    """A group of targets with a common definition."""

    name: str
    level: str
    code: int

    def specs(self, seed: int, n: int = 2) -> list[TargetSpec]: ...

    def values(self, spec: TargetSpec, X: np.ndarray) -> np.ndarray: ...

    def n_outputs(self, spec: TargetSpec) -> int: ...

    def output_names(self, spec: TargetSpec) -> tuple[str, ...]: ...


class _SingleOutput:
    def n_outputs(self, spec: TargetSpec) -> int:
        return 1

    def output_names(self, spec: TargetSpec) -> tuple[str, ...]:
        return (spec.name,)


def _unit(rng: np.random.Generator, *shape: int) -> np.ndarray:
    """Random unit vectors along the last axis."""
    v = rng.standard_normal(shape)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def multi_indices(n: int, min_degree: int, max_degree: int) -> list[tuple[int, ...]]:
    """Multi-indices of ``n`` non-negative integers with total degree in range.

    Ordered by total degree, then by decreasing first index.
    """
    out = [
        a
        for a in itertools.product(range(max_degree + 1), repeat=n)
        if min_degree <= sum(a) <= max_degree
    ]
    return sorted(out, key=lambda a: (sum(a), tuple(-k for k in a)))


def legendre_product(X: np.ndarray, index: tuple[int, ...]) -> np.ndarray:
    """Normalized product ``prod_k sqrt(2 i_k + 1) P_{i_k}(x_k)``.

    The products are orthonormal under the uniform distribution on
    ``[-1, 1]^n``.
    """
    out = np.ones(len(X))
    for k, i in enumerate(index):
        if i:
            c = np.zeros(i + 1)
            c[i] = 1.0
            out *= np.sqrt(2 * i + 1) * legendre.legval(X[:, k], c)
    return out


def _check_dim(X: np.ndarray, n: int, spec: TargetSpec) -> None:
    if X.ndim != 2 or X.shape[1] != n:
        raise ValueError(f"{spec.family}/{spec.name} needs inputs of shape (N, {n})")


class LinearTargets(_SingleOutput):
    """Level 2: ``f(x) = a . x + b`` with ``a`` a random unit vector, ``b ~ U[-1, 1]``."""

    name = "linear"
    level = "2"
    code = 2
    tags = ("proj_a", "proj_b", "proj_c")

    def specs(self, seed: int, n: int = 2) -> list[TargetSpec]:
        out = []
        for i, tag in enumerate(self.tags):
            rng = seeds.stream(seed, seeds.TARGETS, self.code, i)
            a = _unit(rng, n)
            b = float(rng.uniform(-1.0, 1.0))
            out.append(TargetSpec.make(self.name, tag, a=a, b=b))
        return out

    def values(self, spec: TargetSpec, X: np.ndarray) -> np.ndarray:
        a = spec.array("a")
        _check_dim(X, len(a), spec)
        return X @ a + spec.param("b")


class BasisTargets(_SingleOutput):
    """Level 3: random combinations of Fourier, Legendre and Gaussian RBF bases.

    - Fourier: ``sum_k c_k sin(w_k u_k . x + pi k / 5)`` with ``w = (1, 2, 3, 5, 7)``
      and each ``u_k`` a random unit vector; ``c`` a random unit vector.
    - Legendre: ``sum c_a L_a(x)`` over the normalized Legendre products of total
      degree 1 to 5; ``c`` a random unit vector, so the signal has unit variance.
    - RBF: ``sum_k c_k exp(-|x - mu_k|^2 / (2 * 0.3^2))`` with 6 centres uniform
      on ``[-0.8, 0.8]^n`` shared by all RBF signals; ``c`` standard normal.
    """

    name = "basis"
    level = "3"
    code = 3
    n_signals = 5
    frequencies = (1.0, 2.0, 3.0, 5.0, 7.0)
    legendre_max_degree = 5
    n_centres = 6
    rbf_width = 0.3

    def specs(self, seed: int, n: int = 2) -> list[TargetSpec]:
        out = []
        n_freq = len(self.frequencies)
        for j in range(self.n_signals):
            rng = seeds.stream(seed, seeds.TARGETS, self.code, 0, j)
            c = _unit(rng, n_freq)
            u = _unit(rng, n_freq, n)
            out.append(
                TargetSpec.make(
                    self.name,
                    f"fourier_{j}",
                    basis="fourier",
                    c=c,
                    u=u,
                    w=self.frequencies,
                )
            )
        indices = multi_indices(n, 1, self.legendre_max_degree)
        for j in range(self.n_signals):
            rng = seeds.stream(seed, seeds.TARGETS, self.code, 1, j)
            c = _unit(rng, len(indices))
            out.append(
                TargetSpec.make(
                    self.name, f"legendre_{j}", basis="legendre", c=c, indices=indices
                )
            )
        rng = seeds.stream(seed, seeds.TARGETS, self.code, 2, 0)
        centres = rng.uniform(-0.8, 0.8, (self.n_centres, n))
        for j in range(self.n_signals):
            rng = seeds.stream(seed, seeds.TARGETS, self.code, 2, j + 1)
            c = rng.standard_normal(self.n_centres)
            out.append(
                TargetSpec.make(
                    self.name,
                    f"rbf_{j}",
                    basis="rbf",
                    c=c,
                    centres=centres,
                    width=self.rbf_width,
                )
            )
        return out

    def values(self, spec: TargetSpec, X: np.ndarray) -> np.ndarray:
        basis = spec.param("basis")
        c = spec.array("c")
        if basis == "fourier":
            u, w = spec.array("u"), spec.array("w")
            _check_dim(X, u.shape[1], spec)
            K = len(c)
            phase = (X @ u.T) * w + np.pi * np.arange(K) / K
            return np.sin(phase) @ c
        if basis == "legendre":
            indices = spec.param("indices")
            _check_dim(X, len(indices[0]), spec)
            return sum(
                ck * legendre_product(X, a) for ck, a in zip(c, indices, strict=True)
            )
        if basis == "rbf":
            centres = spec.array("centres")
            _check_dim(X, centres.shape[1], spec)
            d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=-1)
            return np.exp(-d2 / (2.0 * spec.param("width") ** 2)) @ c
        raise ValueError(f"unknown basis {basis!r}")


def _quadratic(X):
    return X[:, 0] ** 2 + X[:, 1] ** 2


def _gaussian(X):
    return np.exp(-(X[:, 0] ** 2) - X[:, 1] ** 2)


def _trig_pi(X):
    return np.sin(np.pi * X[:, 0]) * np.cos(np.pi * X[:, 1])


def _rational_ratio(X):
    return X[:, 0] * X[:, 1] / (0.1 + X[:, 0] ** 2 + X[:, 1] ** 2)


def _step_disc(X):
    return np.where(X[:, 0] ** 2 + X[:, 1] ** 2 < 0.5, 1.0, 0.0)


def _runge(X):
    return 1.0 / (1.0 + 25.0 * X[:, 0] ** 2)


def _high_frequency(X):
    return np.sin(10.0 * np.pi * X[:, 0])


def _rosenbrock(X):
    return (1.0 - X[:, 0]) ** 2 + 100.0 * (X[:, 1] - X[:, 0] ** 2) ** 2


def _anisotropic_ridge(X):
    return np.exp(-100.0 * X[:, 0] ** 2 - 0.1 * X[:, 1] ** 2)


def _saddle(X):
    return X[:, 0] ** 2 - X[:, 1] ** 2 + 0.5 * X[:, 0] ** 3


STANDARD_FUNCTIONS = {
    "quadratic": _quadratic,
    "gaussian": _gaussian,
    "trig_pi": _trig_pi,
    "rational_ratio": _rational_ratio,
    "step_disc": _step_disc,
}
ADVERSARIAL_FUNCTIONS = {
    "runge": _runge,
    "high_frequency": _high_frequency,
    "rosenbrock": _rosenbrock,
    "anisotropic_ridge": _anisotropic_ridge,
    "saddle": _saddle,
}
NAMED_FUNCTIONS = {**STANDARD_FUNCTIONS, **ADVERSARIAL_FUNCTIONS}


class NamedTargets(_SingleOutput):
    """Level 4: five standard and five adversarial named functions of two inputs."""

    name = "named"
    level = "4"
    code = 4

    def specs(self, seed: int, n: int = 2) -> list[TargetSpec]:
        if n != 2:
            raise ValueError("the named functions are defined for two inputs only")
        out = [
            TargetSpec.make(self.name, f, group="standard") for f in STANDARD_FUNCTIONS
        ]
        out += [
            TargetSpec.make(self.name, f, group="adversarial")
            for f in ADVERSARIAL_FUNCTIONS
        ]
        return out

    def values(self, spec: TargetSpec, X: np.ndarray) -> np.ndarray:
        _check_dim(X, 2, spec)
        return NAMED_FUNCTIONS[spec.name](X)


class MultiTarget:
    """Level 5: the five standard named functions as one task with K outputs.

    The task is read out by one shared readout of rank ``rank``.
    """

    name = "multi"
    level = "5"
    code = 5
    rank = 3

    def specs(self, seed: int, n: int = 2) -> list[TargetSpec]:
        if n != 2:
            raise ValueError("the named functions are defined for two inputs only")
        return [
            TargetSpec.make(
                self.name,
                "standard_suite",
                functions=tuple(STANDARD_FUNCTIONS),
                rank=self.rank,
            )
        ]

    def values(self, spec: TargetSpec, X: np.ndarray) -> np.ndarray:
        _check_dim(X, 2, spec)
        return np.column_stack([NAMED_FUNCTIONS[f](X) for f in spec.param("functions")])

    def n_outputs(self, spec: TargetSpec) -> int:
        return len(spec.param("functions"))

    def output_names(self, spec: TargetSpec) -> tuple[str, ...]:
        return tuple(spec.param("functions"))


class CapacitySpectrum(_SingleOutput):
    """Level CS: every normalized Legendre product of total degree 1 to ``degree``.

    For two inputs the targets are ``sqrt((2i + 1)(2j + 1)) P_i(x_0) P_j(x_1)``
    with ``1 <= i + j <= degree``, named ``cs_i_j``. The readout R^2 of each is
    its capacity.

    Args:
        degree: Maximum total degree ``D``.
    """

    name = "capacity"
    level = "CS"
    code = 9

    def __init__(self, degree: int = 8) -> None:
        self.degree = int(degree)

    def specs(self, seed: int, n: int = 2) -> list[TargetSpec]:
        return [
            TargetSpec.make(
                self.name, "cs_" + "_".join(map(str, a)), index=a, degree=sum(a)
            )
            for a in multi_indices(n, 1, self.degree)
        ]

    def values(self, spec: TargetSpec, X: np.ndarray) -> np.ndarray:
        index = spec.param("index")
        _check_dim(X, len(index), spec)
        return legendre_product(X, index)


FAMILIES: dict[str, TargetFamily] = {
    f.name: f
    for f in (
        LinearTargets(),
        BasisTargets(),
        NamedTargets(),
        MultiTarget(),
        CapacitySpectrum(),
    )
}
LEVELS: dict[str, str] = {f.level: f.name for f in FAMILIES.values()}


def family(name: str) -> TargetFamily:
    """Return the registered family ``name``."""
    try:
        return FAMILIES[name]
    except KeyError:
        raise KeyError(f"unknown target family {name!r}") from None


def level_specs(
    level: str, seed: int, n: int = 2, cs_degree: int = 8
) -> list[TargetSpec]:
    """Target specs of one level (``"2"``, ``"3"``, ``"4"``, ``"5"`` or ``"CS"``)."""
    if level == "CS":
        return CapacitySpectrum(cs_degree).specs(seed, n)
    return family(LEVELS[level]).specs(seed, n)
