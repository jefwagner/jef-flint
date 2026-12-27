"""Operations on arrays of different shapes, which follow numpy's broadcasting."""

import math
import operator
import random

import numpy as np
import pytest

import jef_flint
from jef_flint import flint, flint_array

INF, NAN = math.inf, math.nan
COMPARISONS = [getattr(operator, name) for name in ("eq", "ne", "lt", "le", "gt", "ge")]
OPERATORS = [getattr(operator, name) for name in ("add", "sub", "mul", "truediv", "pow")]
FUNCTIONS = [jef_flint.log, jef_flint.atan2, jef_flint.hypot]
METHODS = [flint_array.log, flint_array.atan2, flint_array.hypot]
OPERATIONS = COMPARISONS + OPERATORS + FUNCTIONS
MAX = np.finfo("f8").max
EDGES = [(1, 1), (0, 0), (0.1, 0.3), (-2, -1), (-1, 3), (2, 2), (0, 4), (-2, 0)]
EDGES += [(-3, -3), (MAX, INF), (-INF, INF), (NAN, NAN)]


def pairs_of_shapes(count, most=300):
    """Random pairs of shapes, of which about half fit together."""
    rng = random.Random(20261227)
    pairs = []
    while len(pairs) < count:
        full = rng.choices([0, 1, 2, 3], [1, 4, 6, 6], k=rng.randint(0, 8))
        a, b = ([1 if rng.random() < 0.3 else n for n in full] for _ in range(2))
        if a and rng.random() < 0.4:
            a[rng.randrange(len(a))] = rng.randint(0, 4)
        a, b = tuple(a[rng.randint(0, len(a)) :]), tuple(b)
        if math.prod(map(max, zip((1,) * 8, b))) <= most:
            pairs.append((a, b) if rng.random() < 0.5 else (b, a))
    return pairs


def result_shape(*shapes):
    """The shape that numpy gives, or None."""
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError:
        return None


def array(shape, rng):
    lb, ub = np.array(rng.choices(EDGES, k=math.prod(shape)), dtype="f8").reshape(-1, 2).T
    return flint_array.from_bounds(lb.reshape(shape), ub.reshape(shape))


def key(f):
    """The bits of a flint, with every NaN the same, or a bool."""
    return f if isinstance(f, (bool, np.bool_)) else (float(f.lb).hex(), float(f.ub).hex())


def elements(a, shape):
    """The elements of an array that numpy would use for a result of this shape."""
    positions = np.broadcast_to(np.arange(a.size).reshape(a.shape), shape)
    flat = a.reshape(-1) if a.size else a
    all_elements = [flat[i] for i in range(a.size)]
    return [all_elements[p] for p in positions.ravel()]


def values(result):
    if isinstance(result, flint_array):
        lb, ub = result.lb.ravel().tolist(), result.ub.ravel().tolist()
        return [(x.hex(), y.hex()) for x, y in zip(lb, ub)]
    assert result.dtype == bool
    return result.ravel().tolist()


@pytest.mark.parametrize("op", OPERATIONS, ids=lambda op: op.__name__)
def test_shapes_and_elements_follow_numpy_and_the_scalar(op):
    rng = random.Random(1)
    fitting = 0
    for sa, sb in pairs_of_shapes(250):
        a, b = array(sa, rng), array(sb, rng)
        shape = result_shape(sa, sb)
        if shape is None:
            with pytest.raises(ValueError, match="the shapes don't fit together: "):
                op(a, b)
            continue
        fitting += sa != sb
        result = op(a, b)
        assert result.shape == shape
        expected = [key(op(f, g)) for f, g in zip(elements(a, shape), elements(b, shape))]
        assert values(result) == expected
    assert 80 < fitting < 220


@pytest.mark.parametrize("op", OPERATIONS, ids=lambda op: op.__name__)
def test_numpy_arrays_on_either_side(op):
    rng = random.Random(2)
    for sa, sb in pairs_of_shapes(100):
        x = np.array(rng.choices([0.0, 1.0, -2.0, 0.1, INF], k=math.prod(sa))).reshape(sa)
        a, b = flint_array.from_numpy(x), array(sb, rng)
        for given, converted in [((x, b), (a, b)), ((b, x), (b, a))]:
            if result_shape(sa, sb) is None:
                with pytest.raises(ValueError, match="fit together"):
                    op(*given)
            else:
                result, expected = op(*given), op(*converted)
                assert type(result) is type(expected)
                assert result.shape == expected.shape
                assert values(result) == values(expected)


@pytest.mark.parametrize("i", range(3))
def test_methods_and_lists(i):
    a = flint_array.from_list([[1, 2, 3], [4, 5, 6]])
    for other in ([1, 2, 3], [[2], [3]], [2], np.array([0.5, 2.0, 3.0])):
        read = flint_array.from_list if type(other) is list else flint_array.from_numpy
        converted = read(other)
        expected = values(FUNCTIONS[i](a, converted))
        assert values(METHODS[i](a, other)) == values(FUNCTIONS[i](a, other)) == expected
        assert FUNCTIONS[i](other, a).shape == (2, 3)
    with pytest.raises(ValueError, match="fit together"):
        METHODS[i](a, [1, 2])


def test_the_example_of_the_goal():
    points = flint_array.from_numpy(np.arange(300.0).reshape(100, 3))
    moved = points + np.array([0.1, 0.2, 0.3])
    assert moved.shape == (100, 3)
    assert (moved == np.arange(300.0).reshape(100, 3) + [0.1, 0.2, 0.3]).all()


def test_messages_name_both_shapes():
    a, b = flint_array.from_list([[1, 2, 3], [4, 5, 6]]), flint_array.from_list([1, 2])
    for op in OPERATIONS:
        with pytest.raises(ValueError, match=r"fit together: \(2, 3\) and \(2,\)$"):
            op(a, b)
        with pytest.raises(ValueError, match=r"fit together: \(2,\) and \(2, 3\)$"):
            op(b, a)
    message = r"can't assign an array of shape \(2,\) to the shape \(2, 3\)$"
    with pytest.raises(ValueError, match=message):
        a[...] = b


def test_result_too_large_for_memory():
    # 2**44 elements: more than the address space of a process can hold
    x = flint_array.from_numpy(np.ones(2**22))
    a, b = x.reshape(-1, 1), x.reshape(1, -1)
    for op in OPERATIONS:
        with pytest.raises(MemoryError, match=r"\(4194304, 4194304\)"):
            op(a, b)


def test_augmented_assignment_makes_a_new_array():
    a = b = flint_array.from_list([1, 2, 3])
    a += flint_array.from_list([[10], [20]])
    assert a.shape == (2, 3) and (a == np.array([[11, 12, 13], [21, 22, 23]])).all()
    assert b.shape == (3,) and (b.lb == [1, 2, 3]).all()


# ---- Assignment ----


def test_assignment_follows_numpy():
    rng = random.Random(3)
    done = failed = 0
    for sa, sb in pairs_of_shapes(600):
        x = np.arange(float(math.prod(sa))).reshape(sa)
        y = (-1 - np.arange(float(math.prod(sb)))).reshape(sb)
        indices = [(...,)]
        if sa:
            indices.append((slice(None, None, -1),))
            indices.append((..., slice(rng.randint(0, 2), None, rng.choice([1, 2]))))
        if len(sa) > 1 and sa[0]:
            indices.append((rng.randrange(sa[0]),))
        for index in indices:
            expected = x.copy()
            a, b = flint_array.from_bounds(x, x), flint_array.from_bounds(y, y)
            exported = a.lb
            try:
                expected[index] = y
            except ValueError:
                with pytest.raises(ValueError, match="can't assign an array of shape"):
                    a[index] = b
                failed += 1
            else:
                a[index] = b
                done += 1
            assert a.shape == sa
            assert np.array_equal(a.lb, expected) and np.array_equal(a.ub, expected)
            assert np.array_equal(exported, x)
    assert done > 300 and failed > 300


def test_assigning_a_part_of_an_array_to_the_whole():
    a = flint_array.from_list([[1, 2, 3], [4, 5, 6]])
    lb, ub = a.lb, a.ub
    a[:] = a[1]
    assert a.lb.tolist() == a.ub.tolist() == [[4, 5, 6], [4, 5, 6]]
    a[:] = a[:, 2:]
    assert a.lb.tolist() == [[6, 6, 6], [6, 6, 6]]
    assert lb.tolist() == ub.tolist() == [[1, 2, 3], [4, 5, 6]]


def test_one_element_takes_no_array_with_axes():
    a = flint_array.from_list([[1, 2, 3], [4, 5, 6]])
    for value in ([1.0], [[1.0]]):
        with pytest.raises(ValueError, match="can't assign"):
            a[0, 0] = np.array(value)
    a[0, 0] = np.array(7)
    a[0, 1, ...] = np.array([8])
    assert a.lb.tolist() == [[7, 8, 3], [4, 5, 6]]


def test_from_bounds_does_not_broadcast():
    with pytest.raises(ValueError, match=r"the shapes differ: \(2, 3\) and \(3,\)"):
        flint_array.from_bounds(np.zeros((2, 3)), np.ones(3))


def test_lists_are_not_operands():
    a = flint_array.from_list([[1, 2, 3], [4, 5, 6]])
    for op in OPERATORS:
        with pytest.raises(TypeError):
            op(a, [1, 2, 3])
