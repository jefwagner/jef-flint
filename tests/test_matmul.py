"""`@` and `dot`, which follow numpy's rules for shapes and contain the exact result."""

import math
import random
from fractions import Fraction

import numpy as np
import pytest

from jef_flint import flint, flint_array

INF, NAN = math.inf, math.nan


def bits(x):
    return np.asarray(x.lb).tobytes(), np.asarray(x.ub).tobytes()


def random_array(rng, shape):
    """Exact numbers, floats from numpy, or intervals that can contain 0."""
    x = np.array([rng.uniform(-1, 1) for _ in range(math.prod(shape))]).reshape(shape)
    width = np.array([rng.random() for _ in range(math.prod(shape))]).reshape(shape)
    kind = rng.randrange(3)
    if kind == 0:
        return flint_array.from_bounds(x, x)
    return flint_array.from_numpy(x) if kind == 1 else flint_array.from_bounds(x, x + width)


def fractions(a):
    """The bounds as object arrays of fractions, on which numpy's @ is exact."""
    return [np.vectorize(Fraction, otypes=[object])(bound) for bound in (a.lb, a.ub)]


def exact_product(a, b):
    """The exact lower and upper bounds of a @ b."""
    # Each product needs the smallest and the largest of four, before adding up.
    (al, au), (bl, bu) = fractions(a), fractions(b)
    if al.ndim == 1:
        al, au = al[None], au[None]
    column = bl.ndim == 1
    if column:
        bl, bu = bl[:, None], bu[:, None]
    # shape (..., rows, 1, len) times (..., 1, columns, len)
    al, au = al[..., :, None, :], au[..., :, None, :]
    bl, bu = (np.swapaxes(x, -1, -2)[..., None, :, :] for x in (bl, bu))
    products = [al * bl, al * bu, au * bl, au * bu]
    lb = np.minimum(np.minimum(*products[:2]), np.minimum(*products[2:])).sum(axis=-1)
    ub = np.maximum(np.maximum(*products[:2]), np.maximum(*products[2:])).sum(axis=-1)
    if column:
        lb, ub = lb[..., 0], ub[..., 0]
    if a.ndim == 1:
        axis = -1 if column else -2
        lb, ub = np.take(lb, 0, axis), np.take(ub, 0, axis)
    return np.asarray(lb), np.asarray(ub)


def assert_contains(result, lb, ub):
    """The exact bounds are inside, and not far."""
    got = np.asarray(result.lb), np.asarray(result.ub)
    assert got[0].shape == lb.shape
    for low, high, exact_low, exact_high in zip(*(x.flat for x in (*got, lb, ub))):
        assert low <= exact_low and exact_high <= high
        for bound, exact in (low, exact_low), (high, exact_high):
            room = 4 * math.ulp(bound) + 1e-29
            assert abs(Fraction(float(bound)) - exact) <= room


def test_random_shapes_follow_numpy():
    rng = random.Random(1)
    counts = dict(fits=0, scalar=0, wrong=0, empty=0, large=0)
    for turn in range(3000):
        ndims = [rng.choice([1, 1, 2, 2, 3, 4, 8]) for _ in range(2)]
        stack = [rng.choice([0, 1, 1, 1, 2, 2, 3]) for _ in range(6)]
        rows, n, columns = (rng.choice([0, 1, 1, 2, 3, 4, 9]) for _ in range(3))
        shapes = []
        for ndim, end in zip(ndims, ((rows, n), (n, columns))):
            dims = [1 if rng.random() < 0.5 else d for d in stack[8 - ndim :]]
            shapes.append((*dims, *end) if ndim > 1 else (n,))
        if rng.random() < 0.15:
            wrong = list(shapes[0])
            wrong[rng.randrange(len(wrong))] += 1
            shapes[0] = tuple(wrong)
        if any(math.prod(shape) > 500 for shape in shapes):
            continue
        a, b = (random_array(rng, shape) for shape in shapes)
        try:
            expected = np.ones(shapes[0]) @ np.ones(shapes[1])
        except ValueError:
            for product in (lambda: a @ b, lambda: a.lb @ b, lambda: a @ b.lb):
                with pytest.raises(ValueError, match="don't fit together") as info:
                    product()
                assert all(str(shape) in str(info.value) for shape in shapes)
            counts["wrong"] += 1
            continue
        result = a @ b
        assert type(result) is (flint if isinstance(expected, np.generic) else flint_array)
        assert np.shape(result.lb) == np.shape(expected), shapes
        if n == 0:
            assert not np.any(result.lb) and not np.any(result.ub)
        elif np.size(expected) <= 200:
            assert_contains(result, *exact_product(a, b))
        counts["fits"] += 1
        counts["scalar"] += type(result) is flint
        counts["empty"] += np.size(expected) == 0
        counts["large"] += np.ndim(expected) == 8
        if max(len(shape) for shape in shapes) <= 2:
            assert bits(a.dot(b)) == bits(result)
    assert counts["fits"] > 1000 and counts["wrong"] > 100, counts
    assert min(counts[x] for x in ("scalar", "empty", "large")) > 100, counts


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u1", ">f8"])
def test_numpy_arrays_on_either_side(dtype):
    x = np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    a = flint_array.from_list([[1, 0.5], [0.25, 2], [3, 0.1]])
    of_x = flint_array.from_numpy(x)
    for result, expected in (
        (x @ a, of_x @ a),
        (a @ x, a @ of_x),
        (a.dot(x), a @ of_x),
        (x[0] @ a, of_x[0] @ a),
        (a @ x[:, 1], a @ of_x[:, 1]),
        (a[:, 0] @ x[1], a[:, 0] @ of_x[1]),
    ):
        assert type(result) is type(expected) and bits(result) == bits(expected)


def test_views_of_numpy_arrays():
    rng = np.random.default_rng(1)
    x, a = rng.random((6, 8)), flint_array.from_numpy(rng.random((3, 4)))
    readonly = x[:3, :4].copy()
    readonly.flags.writeable = False
    for view in (x[::2, ::-2], x.T[:4, :3].T, readonly, np.broadcast_to(x[0, :4], (3, 4))):
        assert bits(a.T @ view) == bits(a.T @ view.copy())
        assert bits(view @ a.T) == bits(view.copy() @ a.T)


def test_exact_small_products():
    a = flint_array.from_list([[1, 2], [3, 4]])
    assert (a @ a == np.array([[7, 10], [15, 22]])).all()
    assert (a @ a != np.array([[8, 11], [16, 23]])).all()
    assert a[0] @ a[1] == 11 and type(a[0] @ a[1]) is flint
    assert (a @ a[0] == np.array([5, 11])).all()
    nothing = flint_array.from_numpy(np.ones((2, 0))) @ np.ones((0, 3))
    assert nothing.shape == (2, 3) and not nothing.lb.any() and not nothing.ub.any()


def test_in_place_makes_a_new_array():
    a = b = flint_array.from_list([[1, 2], [3, 4]])
    a @= a
    assert a is not b and b[0, 0] == 1 and a[0, 0] == 7
    x = np.eye(2)
    with pytest.raises(TypeError):  # numpy doesn't ask us here, unlike for +=
        x @= b


def test_refused_operands():
    a = flint_array.from_list([[1, 2], [3, 4]])
    for scalar in (2, 0.5, flint(2), np.float64(2), np.int32(2)):
        for product in (lambda: a @ scalar, lambda: scalar @ a, lambda: a.dot(scalar)):
            with pytest.raises(TypeError, match=r"\*|unsupported operand"):
                product()
        with pytest.raises(TypeError, match=r"multiply by a number with \*"):
            a.dot(scalar)
    without_axes = flint_array.from_numpy(np.array(2.0))
    for product in (
        lambda: a @ without_axes,
        lambda: without_axes @ a,
        lambda: a @ np.array(2.0),
        lambda: np.array(2.0) @ a,
        lambda: a.dot(without_axes),
        lambda: without_axes.dot(a),
    ):
        with pytest.raises(ValueError, match="at least one dimension"):
            product()
    for wrong in ({1, 2}, range(2), "a", None, {1: 2}):
        for product in (lambda: a @ wrong, lambda: wrong @ a):
            with pytest.raises(TypeError, match="unsupported operand"):
                product()
        with pytest.raises(TypeError, match="needs a flint_array, a numpy array or a list, not"):
            a.dot(wrong)
    for wrong in (np.ones((2, 2), complex), np.ones((2, 2), bool), np.array([["a"]])):
        for product in (lambda: a @ wrong, lambda: wrong @ a, lambda: a.dot(wrong)):
            with pytest.raises(TypeError):
                product()


def test_dot_refuses_more_than_two_dimensions():
    a, stack = flint_array.from_numpy(np.ones((2, 2))), np.ones((3, 2, 2))
    assert (a @ stack).shape == (3, 2, 2)
    for product in (
        lambda: a.dot(stack),
        lambda: flint_array.from_numpy(stack).dot(a),
        lambda: flint_array.from_numpy(stack).dot(np.ones(2)),
    ):
        with pytest.raises(ValueError, match="use @ for stacks of matrices"):
            product()


def test_special_values():
    def one(lb, ub):
        return flint_array.from_bounds(np.array([lb, 1.0]), np.array([ub, 1.0]))

    everything, zero, two = one(-INF, INF), one(0.0, 0.0), one(2.0, 2.0)
    result = everything @ zero
    assert (result.lb, result.ub) == (-INF, INF)
    # the finite bound stays narrow
    result = one(1.0, INF) @ two
    assert result.ub == INF and 3 - 1e-15 < result.lb <= 3
    assert math.isnan((one(NAN, NAN) @ zero).lb)
    result = one(0.0, 1.0) @ one(np.finfo("f8").max, INF)
    assert result.ub == INF and 1 - 1e-15 < result.lb <= 1


def test_width_of_a_long_dot_product():
    x, y = np.random.default_rng(2).random((2, 100_000))
    a, b = flint_array.from_bounds(x, x), flint_array.from_bounds(y, y)
    result = a @ b
    assert result.ub - result.lb <= 4 * math.ulp(result.lb)
    exact = sum(Fraction(p) * Fraction(q) for p, q in zip(x.tolist(), y.tolist()))
    assert result.lb <= exact <= result.ub


def test_result_too_large_for_memory():
    n = 2**22
    long = flint_array.from_numpy(np.ones((n, 1)))
    with pytest.raises(MemoryError):
        long @ np.ones((1, n))
    with pytest.raises(MemoryError):
        long.dot(np.ones((1, n)))
