"""Lists and tuples as operands: each stands for the array that `from_list` makes of it."""

import math
import operator

import numpy as np
import pytest

from jef_flint import flint, flint_array

INF, NAN = math.inf, math.nan
ARITHMETIC = [operator.add, operator.sub, operator.mul, operator.truediv, operator.pow]
COMPARISONS = [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]
IN_PLACE = [operator.iadd, operator.isub, operator.imul, operator.itruediv, operator.ipow]
read = flint_array.from_list

# 0.1 is widened and 3 is not, which numpy's own reading of the list would lose
MIXED = [3, 0.1, flint.from_bounds(1, 2)]
LISTS = [
    MIXED,
    tuple(MIXED),
    [np.float32(0.1), np.int8(3), -0.0],
    [INF, NAN, 2**60 + 1],
    [2],
    [[2], [0.3]],
    ([1, 2, 3], (4, 5, 0.6)),
    [[MIXED], [[4, 5, 6]]],
]
OTHERS = [
    flint(0.3),
    flint(NAN),
    read(MIXED),
    read([0.3]),
    read([[1, 2, 3], [0.1, 0.2, 0.3]]),
    flint_array.from_numpy(np.array(2.5)),
]


def exact(result):
    """What an operator gave: its type, shape and all bits, with every NaN made the same."""
    if isinstance(result, (flint, flint_array)):
        bounds = [np.array(result.lb), np.array(result.ub)]
        for x in bounds:
            x[np.isnan(x)] = NAN
        return type(result), bounds[0].shape, [x.tobytes() for x in bounds]
    assert type(result) is np.ndarray and result.dtype == bool
    return bool, result.shape, result.tolist()


@pytest.mark.parametrize("op", ARITHMETIC + COMPARISONS, ids=lambda op: op.__name__)
@pytest.mark.parametrize("other", OTHERS, ids=repr)
@pytest.mark.parametrize("x", LISTS, ids=repr)
def test_a_list_is_the_array_of_from_list(op, other, x):
    before = repr(x)
    assert exact(op(other, x)) == exact(op(other, read(x)))
    assert exact(op(x, other)) == exact(op(read(x), other))
    assert repr(x) == before


def test_each_number_keeps_its_own_type():
    just_above_1 = flint.from_bounds(math.nextafter(1, 2), 2)
    assert (just_above_1 == [1, 1.0]).tolist() == [False, True]


def test_comparison_gives_an_array_of_bools():
    a = read([1, 2])
    assert (a == [1, 3]).tolist() == ([1, 3] == a).tolist() == [True, False]
    assert (a != (1, 3)).tolist() == [False, True]
    assert (flint(1) == [1, 2]).tolist() == [True, False]
    assert (a == [[1], [2]]).tolist() == [[True, False], [False, True]]
    assert (flint(1) == []).shape == (0,)


@pytest.mark.parametrize("x", [[1, 0.1], (1, 0.1), [[1, 2], [3, 0.1]]], ids=repr)
def test_matrix_products(x):
    a = read([[1, 0.2], [0.3, 4]])
    for b in (a, a[0]):
        assert exact(b @ x) == exact(b.dot(x)) == exact(b @ read(x))
        assert exact(x @ b) == exact(read(x) @ b)
    with pytest.raises(ValueError, match="fit together for a matrix product"):
        a @ [1, 2, 3]
    with pytest.raises(ValueError, match="fit together for a matrix product"):
        [1, 2, 3] @ a
    with pytest.raises(ValueError, match="fit together for a matrix product"):
        a.dot([])


@pytest.mark.parametrize("op", IN_PLACE, ids=lambda op: op.__name__)
def test_in_place(op):
    a, x = read([1, 0.5]), [2, 0.3]
    assert exact(op(a, x)) == exact(op(read([1, 0.5]), read(x)))
    assert exact(op(x, a)) == exact(op(read(x), a))
    assert exact(op(x, flint(2))) == exact(op(read(x), flint(2)))
    assert a[0] == 1 and x == [2, 0.3]


def test_adding_in_place_to_a_list_does_not_append():
    a = read([10, 20])
    x = same = [1, 2]
    x += a
    assert type(x) is flint_array and (x == [11, 22]).all()
    assert same == [1, 2]
    b = a
    b @= [1, 1]
    assert type(b) is flint and b == 30


# ---- Assigning ----


@pytest.mark.parametrize(
    "key, value",
    [
        (0, [7, 0.1, 9]),
        (0, (7, 0.1, 9)),
        (slice(None), [7, 0.1, 9]),
        (slice(None), [[0.1], [8]]),
        ((slice(None), slice(0, 2)), [[1, 2], [3, 0.1]]),
        ([1, 0], [[1, 2, 3], [4, 5, 0.1]]),
        ((slice(None), [2, 0]), [7, 0.1]),
        (np.array([[True, False, True], [False, True, False]]), [7, 0.1, 9]),
        (np.array([False, True]), [0.1]),
        ((None, 0), [[7, 0.1, 9]]),
    ],
    ids=repr,
)
def test_assigning_a_list(key, value):
    a, b = read([[1, 2, 3], [4, 5, 6]]), read([[1, 2, 3], [4, 5, 6]])
    before = exact(a)
    a[key] = value
    b[key] = read(value)
    assert exact(a) == exact(b) != before


@pytest.mark.parametrize(
    "key, value, error",
    [
        (0, [1, 2], ValueError),
        (0, [], ValueError),
        (0, [[1, 2, 3], [4, 5, 6]], ValueError),
        (0, [1, [2], 3], ValueError),
        (0, [1, 2, "3"], TypeError),
        (0, [1, 2, None], TypeError),
        (0, [1, 2, 10**400], OverflowError),
        ((0, 0), [1], ValueError),
        ([0, 1], [1, 2], ValueError),
        (np.ones((2, 3), bool), [1, 2], ValueError),
        (np.ones((2, 3), bool), [1, 2, 3, 4, 5, "6"], TypeError),
    ],
    ids=repr,
)
def test_failed_assignment_changes_nothing(key, value, error):
    a = read([[1, 2, 3], [4, 5, 6]])
    before = exact(a)
    with pytest.raises(error):
        a[key] = value
    assert exact(a) == before


# ---- Errors ----

DEEP = [[[[[[[[[1]]]]]]]]]
INSIDE_ITSELF = [1]
INSIDE_ITSELF[0] = INSIDE_ITSELF


@pytest.mark.parametrize("op", ARITHMETIC + COMPARISONS, ids=lambda op: op.__name__)
@pytest.mark.parametrize("f", [flint(1), read([1, 2])], ids=repr)
def test_lists_that_are_no_array(op, f):
    for x, error, message in [
        (["x"], TypeError, "a list needs flints"),
        ([1, None], TypeError, "a list needs flints"),
        ([1, 1j], TypeError, "a list needs flints"),
        ([np.ones(2)], TypeError, "list of arrays"),
        ([read([1, 2])], TypeError, "list of arrays"),
        ([1, [2]], ValueError, "different lengths or depths"),
        ([[1, 2], [3]], ValueError, "different lengths or depths"),
        (DEEP, ValueError, "at most 8"),
        (INSIDE_ITSELF, ValueError, "at most 8"),
        ([10**400], OverflowError, "too large"),
    ]:
        for left, right in [(f, x), (x, f), (f, tuple(x)), (tuple(x), f)]:
            with pytest.raises(error, match=message):
                op(left, right)


@pytest.mark.parametrize("op", ARITHMETIC + COMPARISONS, ids=lambda op: op.__name__)
def test_shapes_that_do_not_fit(op):
    for x in ([1, 2, 3], [], [[1, 2, 3]]):
        for left, right in [(read([1, 2]), x), (x, read([1, 2]))]:
            with pytest.raises(ValueError, match="the shapes don't fit together"):
                op(left, right)


@pytest.mark.parametrize("other", [None, "ab", {1, 2}, range(2), {1: 2}, 1j, b"ab"], ids=repr)
@pytest.mark.parametrize("f", [flint(1), read([1, 2])], ids=repr)
def test_other_types_are_no_operands(f, other):
    assert (f == other) is (other == f) is False
    assert (f != other) is (other != f) is True
    for op in ARITHMETIC + COMPARISONS[2:]:
        with pytest.raises(TypeError):
            op(f, other)
        with pytest.raises(TypeError):
            op(other, f)


def test_a_flint_among_lists_has_no_single_truth_value():
    assert flint(1) in [flint(1), [1, 2]]
    with pytest.raises(ValueError, match="truth value"):
        flint(1) in [[1, 2], flint(1)]


# ---- Unary plus ----


def test_plus_keeps_the_bounds():
    for f in (flint(0.1), flint(-0.0), flint(NAN), flint(1) / 0, flint.from_bounds(1, INF)):
        assert exact(+f) == exact(f)
    for a in (read([[0.1, -0.0], [NAN, INF]]), read([]), OTHERS[-1]):
        assert exact(+a) == exact(a)


def test_plus_gives_an_independent_array():
    a = read([1, 2])
    b = +a
    b[0] = 5
    assert a[0] == 1 and b[0] == 5
    a[1] = 7
    assert b[1] == 2
