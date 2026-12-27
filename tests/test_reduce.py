"""Reductions of a flint_array: sum, prod, mean, min and max."""

import math
import random
from fractions import Fraction

import numpy as np
import pytest

import jef_flint
from jef_flint import flint, flint_array

INF, NAN = math.inf, math.nan
NAMES = ["sum", "prod", "mean", "min", "max"]
MAX = np.finfo("f8").max
AXIS_ERROR = getattr(np, "exceptions", np).AxisError


def exact(x):
    x = np.asarray(x, dtype="f8")
    return flint_array.from_bounds(x, x)


def bounds(f):
    return f.lb, f.ub


def random_calls(count, most=400):
    """Random shapes with arguments for a reduction, of which some are wrong."""
    rng = random.Random(20261227)
    for _ in range(count):
        while True:
            shape = tuple(rng.choices([0, 1, 2, 3, 5], [1, 3, 6, 6, 3], k=rng.randint(0, 8)))
            if math.prod(max(n, 1) for n in shape) <= most:
                break
        ndim = len(shape)
        wrong = rng.random() < 0.1
        axes = rng.sample(range(ndim), rng.randint(0, ndim))
        axes = [axis - ndim if rng.random() < 0.3 else axis for axis in axes]
        if wrong:
            axes.append(rng.choice([ndim, -ndim - 1, *axes]))
        kind = rng.random()
        if kind < 0.2:
            axis = None
        elif kind < 0.5:
            axis = rng.randint(-ndim - wrong, ndim - 1 + wrong) if ndim else rng.randint(-2, 1)
        else:
            axis = tuple(axes)
        yield shape, {"axis": axis, "keepdims": rng.random() < 0.4}


def groups(shape, axis):
    """The positions of the elements that are reduced to each result."""
    axes = range(len(shape)) if axis is None else np.atleast_1d(np.array(axis, dtype=int))
    axes = {int(a) % max(len(shape), 1) for a in axes}
    kept = [a for a in range(len(shape)) if a not in axes]
    result = {index: [] for index in np.ndindex(*(shape[a] for a in kept))}
    for position, index in enumerate(np.ndindex(*shape)):
        result[tuple(index[a] for a in kept)].append(position)
    return list(result.values())


def contains(lb, ub, value):
    return (lb == -INF or Fraction(lb) <= value) and (ub == INF or value <= Fraction(ub))


@pytest.mark.parametrize("name", NAMES)
def test_shapes_errors_and_values_for_random_axes(name):
    rng = np.random.default_rng(1)
    wrong = empty = checked = 0
    for shape, arguments in random_calls(500):
        lb = rng.uniform(-2, 2, shape)
        ub = lb + rng.uniform(0, 1, shape) * rng.integers(0, 2, shape)
        a = flint_array.from_bounds(*map(np.asarray, (lb, ub)))
        try:
            # numpy's mean refuses axis 0 of an array without dimensions, its sum doesn't
            like = "sum" if name == "mean" else name
            expected = np.asarray(getattr(np.asarray(lb), like)(**arguments))
        except ValueError as error:
            with pytest.raises(ValueError) as info:
                getattr(a, name)(**arguments)
            assert (info.type is AXIS_ERROR) == (type(error) is AXIS_ERROR), arguments
            wrong += 1
            continue
        result = getattr(a, name)(**arguments)
        if expected.shape == ():
            assert type(result) is flint
        else:
            assert type(result) is flint_array and result.shape == expected.shape
        lows, highs = np.ravel(result.lb).tolist(), np.ravel(result.ub).tolist()
        parts = groups(shape, arguments["axis"])
        assert len(parts) == len(lows) == len(highs) == expected.size
        lb, ub = np.ravel(lb).tolist(), np.ravel(ub).tolist()
        for part, low, high in zip(parts, lows, highs):
            x, y = [Fraction(lb[i]) for i in part], [Fraction(ub[i]) for i in part]
            if name in ("min", "max"):
                pick = {"min": min, "max": max}[name]
                assert (low, high) == (pick(x), pick(y))
            elif not part:
                empty += 1
                assert (low, high) == {"sum": (0, 0), "prod": (1, 1), "mean": (-INF, INF)}[name]
            else:
                if name == "prod":
                    least = most = Fraction(1)
                    for pair in zip(x, y):
                        ends = [p * q for p in (least, most) for q in pair]
                        least, most = min(ends), max(ends)
                else:
                    count = 1 if name == "sum" else len(part)
                    least, most = sum(x) / count, sum(y) / count
                assert low <= least and most <= high
                room = 1e-15 * (len(part) + 4) * (1 + max(abs(least), abs(most)))
                assert least - low <= room and high - most <= room
            checked += 1
    assert wrong > 20 and checked > 1000
    assert empty > 5 or name in ("min", "max")


@pytest.mark.parametrize(
    "x",
    [
        np.random.default_rng(1).uniform(0, 1, 100_000),
        np.random.default_rng(2).uniform(-1, 1, 100_000),
        np.array([1e16, 1, -1e16, 1e-16] * 1000),
        np.random.default_rng(3).uniform(-1, 1, 3000) * 2.0 ** np.arange(-1500, 1500).clip(-900, 900),
        np.array([5e-324, 1e-310, -3e-320] * 100),
    ],
    ids=["one sign", "both signs", "cancelling", "all sizes", "subnormal"],
)
def test_sum_is_a_few_ulp_wide(x):
    total = sum(map(Fraction, x.tolist()))
    result = exact(x).sum()
    assert Fraction(result.lb) <= total <= Fraction(result.ub)
    n = x.size
    cancelled = 8 * n * n * 2.0**-106 * np.abs(x).sum() + 4 * n * 5e-324
    assert result.ub - result.lb <= 6 * np.spacing(abs(float(total))) + cancelled


def test_sum_and_mean_agree_with_the_operators():
    rng = np.random.default_rng(4)
    for n in range(1, 40):
        a = flint_array.from_numpy(rng.uniform(-1, 1, n))
        one_by_one = a[0]
        for x in list(a)[1:]:
            one_by_one = one_by_one + x
        total = a.sum()
        assert total == one_by_one and a.mean() * n == total
        assert one_by_one.lb <= total.lb and total.ub <= one_by_one.ub
        assert a.prod() == math.prod(a)
        assert a.min() == min(a) and a.max() == max(a)


def test_intervals_as_a_whole():
    a = flint_array.from_bounds(np.array([0.0, 1.0]), np.array([4.0, 2.0]))
    assert bounds(a.min()) == (0, 2) and bounds(a.max()) == (1, 4)
    assert a.sum().lb < 1 and a.sum().ub > 6
    assert bounds(exact([[3.5]]).sum()) == bounds(exact([[3.5]]).prod()) == (3.5, 3.5)


def test_no_elements():
    a = exact([])
    assert bounds(a.sum()) == (0, 0) and bounds(a.prod()) == (1, 1)
    assert bounds(a.mean()) == bounds(flint(0) / 0) == (-INF, INF)
    for name in ("min", "max"):
        with pytest.raises(ValueError, match=rf"\(0,\) has no {name}imum"):
            getattr(a, name)()
        assert getattr(exact(np.empty((0, 3))), name)(axis=1).shape == (0,)
        with pytest.raises(ValueError, match="no elements"):
            getattr(exact(np.empty((0, 0))), name)(axis=1)


def test_overflow_infinity_and_nan():
    assert bounds(exact([MAX, MAX]).sum()) == (MAX, INF)
    total = exact([MAX, MAX, -MAX, -MAX, 1]).sum()
    assert total.lb <= 1 <= total.ub
    everything = flint(1) / 0
    a = exact([1, 2, 3])
    a[1] = everything
    assert bounds(a.sum()) == bounds(a.mean()) == bounds(a.prod()) == (-INF, INF)
    assert bounds(a.min()) == (-INF, 1) and bounds(a.max()) == (3, INF)
    a[2] = flint(NAN)
    for name in NAMES:
        result = getattr(a, name)()
        assert math.isnan(result.lb) and math.isnan(result.ub)


@pytest.mark.parametrize("name", NAMES)
def test_numpy_functions(name):
    a = flint_array.from_numpy(np.random.default_rng(5).uniform(1, 2, (2, 3, 4)))
    function = getattr(np, name)

    def same(x, y):
        assert type(x) is type(y)
        assert np.array_equal(x.lb, y.lb) and np.array_equal(x.ub, y.ub)

    same(function(a), getattr(a, name)())
    for axis in (0, -1, (0, 2), ()):
        same(function(a, axis=axis), getattr(a, name)(axis))
        same(function(a, axis=axis, keepdims=True), getattr(a, name)(axis, keepdims=True))
    for refused in ({"dtype": "f8"}, {"out": np.zeros(())}):
        with pytest.raises(TypeError, match=f"{name}.*{next(iter(refused))}"):
            getattr(a, name)(**refused)
    with pytest.raises(TypeError):
        function(a, out=np.zeros(()))


@pytest.mark.parametrize("name", NAMES)
def test_wrong_arguments(name):
    reduce = getattr(exact(np.ones((2, 3))), name)
    for axis in (1.0, [0], "0", True, np.True_, (0, None), (False,), {0}):
        with pytest.raises(TypeError, match="axis must be"):
            reduce(axis=axis)
    for axis in (2, -3, (0, 2), 10**30, -(10**30)):
        with pytest.raises(AXIS_ERROR, match="out of bounds"):
            reduce(axis=axis)
    with pytest.raises(ValueError, match="duplicate"):
        reduce(axis=(1, -1))
    with pytest.raises(TypeError):
        reduce(0, True)  # keepdims only by name
    assert reduce(axis=np.int64(-1)).shape == (2,)


def test_result_too_large_for_memory():
    a = exact(np.empty((10**13, 0)))
    for name in ("sum", "prod", "mean"):
        with pytest.raises(MemoryError, match=r"\(10000000000000,\)"):
            getattr(a, name)(axis=1)


def test_star_import_keeps_pythons_functions():
    names = {}
    exec("from jef_flint import *", names)
    assert "flint" in names
    assert not {"sum", "min", "max", "prod", "mean"} & names.keys()
    assert not any(hasattr(jef_flint, name) for name in NAMES)
