import numpy as np

from stepping_stones import seeds


def test_equal_keys_give_equal_streams():
    a = seeds.stream(7, 1, 2, 3).random(5)
    b = seeds.stream(7, 1, 2, 3).random(5)
    assert np.array_equal(a, b)


def test_different_keys_and_seeds_differ():
    a = seeds.stream(7, 1, 2, 3).random(5)
    assert not np.array_equal(a, seeds.stream(7, 1, 2, 4).random(5))
    assert not np.array_equal(a, seeds.stream(8, 1, 2, 3).random(5))


def test_int_seed_and_name_code_are_stable():
    assert seeds.int_seed(0, 1, 2) == seeds.int_seed(0, 1, 2)
    assert 0 <= seeds.int_seed(0, 1, 2) < 2**31
    assert seeds.name_code("quadratic") == seeds.name_code("quadratic")
    assert seeds.name_code("quadratic") != seeds.name_code("gaussian")
