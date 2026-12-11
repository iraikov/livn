import numpy as np
import pytest

from stepping_stones import BlockRecording, RandomMLPSubstrate, Substrate


def test_is_a_substrate_and_deterministic(rng):
    s = RandomMLPSubstrate(seed=4)
    assert isinstance(s, Substrate)
    X = rng.uniform(-1, 1, (10, 2))
    rec = s.simulate(X, block=3)
    assert isinstance(rec, BlockRecording)
    assert rec.block == 3 and rec.z.shape == (10, 16)
    assert np.array_equal(rec.z, RandomMLPSubstrate(seed=4).simulate(X, 3).z)


def test_no_hidden_layers_is_affine(rng):
    s = RandomMLPSubstrate(hidden_sizes=(), n_channels=5, seed=1)
    X = rng.uniform(-1, 1, (50, 2))
    Z = s.respond(X)
    A = np.column_stack([X, np.ones(len(X))])
    coef, *_ = np.linalg.lstsq(A, Z, rcond=None)
    assert np.allclose(A @ coef, Z)


def test_noise_depends_on_block_only(rng):
    s = RandomMLPSubstrate(seed=2, noise_sd=0.1)
    X = rng.uniform(-1, 1, (20, 2))
    first = s.simulate(X, 5).z
    s.simulate(X, 0)  # an unrelated call must not change block 5
    assert np.array_equal(first, s.simulate(X, 5).z)
    assert not np.array_equal(first, s.simulate(X, 6).z)
    assert np.std(first - s.respond(X)) == pytest.approx(0.1, rel=0.3)


def test_describe_is_plain():
    d = RandomMLPSubstrate(seed=9).describe()
    assert d["kind"] == "RandomMLPSubstrate" and d["seed"] == 9
