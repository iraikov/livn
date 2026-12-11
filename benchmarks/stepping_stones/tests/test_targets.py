import json
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pytest

from stepping_stones import (
    LEVELS,
    BasisTargets,
    CapacitySpectrum,
    LinearTargets,
    MultiTarget,
    NamedTargets,
    TargetSpec,
    level_specs,
)
from stepping_stones.targets import legendre_product, multi_indices

ALL_LEVELS = ["2", "3", "4", "5", "CS"]


def _all_specs(seed=0):
    return [s for level in ALL_LEVELS for s in level_specs(level, seed)]


def _grid():
    return np.random.default_rng(0).uniform(-1, 1, (500, 2))


def test_counts():
    counts = {level: len(level_specs(level, 0)) for level in ALL_LEVELS}
    assert counts == {"2": 3, "3": 15, "4": 10, "5": 1, "CS": 44}
    assert len(level_specs("CS", 0, cs_degree=3)) == 9
    assert set(LEVELS) == set(ALL_LEVELS)


def test_names_unique_and_levels():
    specs = _all_specs()
    assert len({s.key for s in specs}) == len(specs)
    assert {s.level for s in level_specs("CS", 0)} == {"CS"}
    assert level_specs("5", 0)[0].output_names() == (
        "quadratic",
        "gaussian",
        "trig_pi",
        "rational_ratio",
        "step_disc",
    )


def test_specs_pickle_and_rebuild_values():
    X = _grid()
    for spec in _all_specs():
        clone = pickle.loads(pickle.dumps(spec))
        assert clone == spec and hash(clone) == hash(spec)
        assert np.array_equal(clone.values(X), spec.values(X))


def test_values_do_not_depend_on_order():
    forward = {s.key: s for s in _all_specs(5)}
    backward = {
        s.key: s
        for level in reversed(ALL_LEVELS)
        for s in reversed(level_specs(level, 5))
    }
    assert forward == backward
    assert {s.key: s for s in _all_specs(6)} != forward


def test_values_identical_in_a_fresh_process():
    code = (
        "import json, sys, numpy as np; sys.path.insert(0, sys.argv[1]);"
        "from stepping_stones import level_specs;"
        "X = np.random.default_rng(0).uniform(-1, 1, (500, 2));"
        "print(json.dumps({'/'.join(s.key): s.values(X).tobytes().hex()"
        " for L in ['CS', '5', '4', '3', '2'] for s in level_specs(L, 2)}))"
    )
    root = str(pathlib.Path(__file__).resolve().parents[2])
    out = subprocess.run(
        [sys.executable, "-c", code, root], capture_output=True, text=True, check=True
    ).stdout
    there = json.loads(out)
    X = _grid()
    here = {"/".join(s.key): s.values(X).tobytes().hex() for s in _all_specs(2)}
    assert there == here


def test_linear_definition():
    for spec in LinearTargets().specs(0):
        a, b = spec.array("a"), spec.param("b")
        assert np.linalg.norm(a) == pytest.approx(1.0) and -1 <= b <= 1
        X = _grid()
        assert np.allclose(spec.values(X), X @ a + b)


def test_basis_definitions():
    specs = {s.name: s for s in BasisTargets().specs(0)}
    X = _grid()
    f = specs["fourier_0"]
    c, u = f.array("c"), f.array("u")
    expected = sum(
        c[k] * np.sin(w * X @ u[k] + np.pi * k / 5)
        for k, w in enumerate((1, 2, 3, 5, 7))
    )
    assert np.allclose(f.values(X), expected)
    assert np.allclose(np.linalg.norm(u, axis=1), 1.0)
    assert len(specs["legendre_0"].param("indices")) == 20
    assert all(1 <= sum(a) <= 5 for a in specs["legendre_0"].param("indices"))
    assert specs["rbf_0"].param("centres") == specs["rbf_4"].param("centres")
    assert np.abs(specs["rbf_0"].array("centres")).max() <= 0.8


def test_legendre_signals_have_unit_variance():
    X = np.random.default_rng(1).uniform(-1, 1, (200_000, 2))
    for spec in BasisTargets().specs(0):
        if spec.param("basis") == "legendre":
            assert np.var(spec.values(X)) == pytest.approx(1.0, abs=0.02)


def test_named_definitions():
    X = np.array([[0.5, -0.25], [0.0, 0.0], [-1.0, 1.0]])
    v = {s.name: s.values(X) for s in NamedTargets().specs(0)}
    x0, x1 = X[:, 0], X[:, 1]
    assert np.allclose(v["trig_pi"], np.sin(np.pi * x0) * np.cos(np.pi * x1))
    assert np.allclose(v["rational_ratio"], x0 * x1 / (0.1 + x0**2 + x1**2))
    assert np.allclose(v["step_disc"], [1.0, 1.0, 0.0])
    assert np.allclose(v["rosenbrock"], (1 - x0) ** 2 + 100 * (x1 - x0**2) ** 2)
    assert set(v) == {
        "quadratic",
        "gaussian",
        "trig_pi",
        "rational_ratio",
        "step_disc",
        "runge",
        "high_frequency",
        "rosenbrock",
        "anisotropic_ridge",
        "saddle",
    }


def test_multi_target_columns():
    X = _grid()
    spec = MultiTarget().specs(0)[0]
    named = {s.name: s for s in NamedTargets().specs(0)}
    Y = spec.values(X)
    assert Y.shape == (500, 5) and spec.param("rank") == 3
    for k, name in enumerate(spec.output_names()):
        assert np.array_equal(Y[:, k], named[name].values(X))


def test_capacity_basis_is_orthonormal():
    X = np.random.default_rng(2).uniform(-1, 1, (200_000, 2))
    specs = CapacitySpectrum(8).specs(0)
    F = np.column_stack([s.values(X) for s in specs])
    gram = F.T @ F / len(X)
    assert np.abs(gram - np.eye(len(specs))).max() < 0.05
    assert specs[0].name == "cs_1_0" and specs[0].param("degree") == 1
    assert max(s.param("degree") for s in specs) == 8


def test_level2_matches_degree_one_capacity_targets():
    X = _grid()
    lin = LinearTargets().specs(0)[0]
    cs = {s.name: s.values(X) for s in CapacitySpectrum(1).specs(0)}
    A = np.column_stack([cs["cs_1_0"], cs["cs_0_1"], np.ones(len(X))])
    coef, *_ = np.linalg.lstsq(A, lin.values(X), rcond=None)
    assert np.allclose(A @ coef, lin.values(X))


def test_general_input_dimension():
    assert len(level_specs("CS", 0, n=3, cs_degree=8)) == 164
    X = np.random.default_rng(0).uniform(-1, 1, (10, 3))
    for level in ("2", "3", "CS"):
        for spec in level_specs(level, 0, n=3, cs_degree=2):
            assert spec.values(X).shape == (10,)
    with pytest.raises(ValueError):
        NamedTargets().specs(0, n=3)
    with pytest.raises(ValueError):
        level_specs("2", 0)[0].values(X)


def test_helpers():
    assert len(multi_indices(2, 1, 5)) == 20
    assert np.allclose(legendre_product(np.zeros((3, 2)), (0, 0)), 1.0)
    spec = TargetSpec.make("named", "quadratic", group="standard")
    with pytest.raises(KeyError):
        spec.param("missing")
