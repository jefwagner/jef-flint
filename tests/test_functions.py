"""The elementary functions, powers and `flint_array.from_list`."""

import builtins
import itertools
import math
import operator
import sys

import numpy as np
import pytest

import jef_flint
from jef_flint import flint, flint_array

INF, NAN = math.inf, math.nan
MAX = sys.float_info.max

# Each function with numbers inside its domain.
UNARY = {
    "sqrt": [0.25, 2.0, 1e300],
    "cbrt": [-8.5, 0.25, 1e300],
    "exp": [-3.5, 0.25, 700.0],
    "exp2": [-3.5, 0.25, 1000.5],
    "expm1": [-3.5, 1e-10, 2.5],
    "log": [0.25, 3.0, 1e300],
    "log2": [0.25, 3.0, 1e300],
    "log10": [0.25, 3.0, 1e300],
    "log1p": [-0.5, 1e-10, 3.0],
    "sin": [-2.0, 0.25, 1e10],
    "cos": [-2.0, 0.25, 1e10],
    "tan": [-2.0, 0.25, 1e10],
    "asin": [-0.75, 0.25, 0.99],
    "acos": [-0.75, 0.25, 0.99],
    "atan": [-0.75, 0.25, 1e10],
    "sinh": [-2.0, 0.25, 700.0],
    "cosh": [-2.0, 0.25, 700.0],
    "tanh": [-2.0, 0.25, 15.0],
    "asinh": [-2.0, 0.25, 1e10],
    "acosh": [1.25, 3.0, 1e10],
    "atanh": [-0.75, 0.25, 0.99],
}
BINARY = {
    "log": [(0.25, 3.0), (10.0, 0.5), (1e300, 7.0)],
    "atan2": [(1.0, 2.0), (1.0, -2.0), (-3.0, -0.5), (-3.0, 0.5)],
    "hypot": [(1.0, 2.0), (-3.0, 0.5), (1e300, 1e300)],
}
# Intervals of every kind, also outside the domains.
EDGES = [
    (0.25, 0.5),
    (1.0, 1.0),
    (0.0, 0.0),
    (-0.5, 0.75),
    (-0.0, 2.0),
    (2.0, 3.5),
    (-7.0, -2.0),
    (-3.0, -3.0),
    (MAX, INF),
    (-INF, INF),
    (NAN, NAN),
]


def interval(lb, ub):
    return flint_array.from_bounds(np.array(lb), np.array(ub))[()]


def bits(f):
    """The bounds of a flint, with every NaN the same and -0.0 unlike 0.0."""
    assert type(f) is flint
    return f.lb.hex(), f.ub.hex()


def assert_same(a, b):
    """Check that two results have the same type, shape and bits."""
    assert type(a) is type(b)
    if type(a) is flint:
        assert bits(a) == bits(b)
    else:
        assert a.shape == b.shape
        for index in np.ndindex(a.shape):
            assert bits(a[index]) == bits(b[index])


def assert_near(f, x):
    """Check that a flint is a tight interval around `x`, which comes from
    `math` and can be off by some ULPs."""
    error = 8 * math.ulp(x)
    assert f.lb - error <= x <= f.ub + error
    assert f.ub - f.lb <= 1e-9 * abs(x)


EDGE_FLINTS = [interval(*e) for e in EDGES]
EDGE_ARRAY = flint_array.from_bounds(*np.array(EDGES).T)


# ---- Values ----


@pytest.mark.parametrize("name", UNARY)
def test_function_agrees_with_math(name):
    for x in UNARY[name]:
        exact = interval(x, x)
        expected = getattr(math, name)(x)
        assert_near(getattr(exact, name)(), expected)
        assert_near(getattr(jef_flint, name)(exact), expected)


@pytest.mark.parametrize("name", BINARY)
def test_function_of_two_arguments_agrees_with_math(name):
    for x, y in BINARY[name]:
        a, b = interval(x, x), interval(y, y)
        expected = getattr(math, name)(x, y)
        assert_near(getattr(a, name)(b), expected)
        assert_near(getattr(jef_flint, name)(a, b), expected)


def test_the_example_of_the_goal():
    assert (jef_flint.sin(math.pi) == 0) is True
    assert (flint(math.pi).sin() == 0) is True
    assert (jef_flint.sin([0, math.pi]) == 0).tolist() == [True, True]


def test_known_values():
    assert jef_flint.cos(math.pi) == -1
    assert jef_flint.exp(0) == 1
    assert jef_flint.log(math.e) == 1
    assert jef_flint.log(8, 2) == 3
    assert jef_flint.atan2(1, 1) == math.pi / 4
    assert jef_flint.hypot(3, 4) == 5


def test_ints_are_exact_and_floats_are_widened():
    assert jef_flint.acosh(1).ub < 1e-300
    assert 1e-8 < jef_flint.acosh(1.0).ub < 1e-7
    assert jef_flint.sqrt(4).ub - jef_flint.sqrt(4).lb < jef_flint.sqrt(4.0).ub - 2 + 1e-15


@pytest.mark.parametrize(
    "name, x",
    [
        ("sqrt", -1),
        ("log", -1),
        ("log2", -1),
        ("log10", -1),
        ("log1p", -2),
        ("asin", 2),
        ("acos", -2),
        ("acosh", 0),
        ("atanh", 2),
    ],
)
def test_outside_the_domain_is_nan(name, x):
    f = getattr(jef_flint, name)(x)
    assert math.isnan(f.lb) and math.isnan(f.ub)


def test_no_value_raises():
    for name, x in itertools.product(UNARY, [0, -1, 1.0, INF, -INF, NAN, MAX]):
        assert type(getattr(jef_flint, name)(x)) is flint


# ---- The function, the method and the elements agree ----


@pytest.mark.parametrize("name", UNARY)
def test_function_method_and_elements_agree(name):
    function = getattr(jef_flint, name)
    scalars = [getattr(f, name)() for f in EDGE_FLINTS]
    for f, expected in zip(EDGE_FLINTS, scalars):
        assert_same(function(f), expected)
    for array in (getattr(EDGE_ARRAY, name)(), function(EDGE_ARRAY)):
        assert_same(array, flint_array.from_list(scalars))


@pytest.mark.parametrize("name", [*BINARY, "pow"])
def test_two_arguments_agree(name):
    if name == "pow":
        function = method = operator.pow
    else:
        function = getattr(jef_flint, name)
        method = getattr(flint, name)
    arrays = [function]
    if name != "pow":
        arrays.append(getattr(flint_array, name))
    n = len(EDGES)
    table = [[method(a, b) for b in EDGE_FLINTS] for a in EDGE_FLINTS]
    for i, j in np.ndindex(n, n):
        assert_same(function(EDGE_FLINTS[i], EDGE_FLINTS[j]), table[i][j])
    for i, f in enumerate(EDGE_FLINTS):
        row = flint_array.from_list(table[i])
        column = flint_array.from_list([line[i] for line in table])
        assert_same(method(f, EDGE_ARRAY), row)
        assert_same(function(f, EDGE_ARRAY), row)
        for of_arrays in arrays:
            assert_same(of_arrays(EDGE_ARRAY, f), column)
            shifted = flint_array.from_list(EDGE_FLINTS[i:] + EDGE_FLINTS[:i])
            expected = [table[k][(k + i) % n] for k in range(n)]
            assert_same(of_arrays(EDGE_ARRAY, shifted), flint_array.from_list(expected))


def test_arrays_keep_their_shape_and_value():
    a = flint_array.from_numpy(np.arange(1.0, 25.0).reshape(2, 3, 4))
    before = a[...]
    b = a.T.sqrt()
    assert b.shape == (4, 3, 2)
    for i, j, k in np.ndindex(a.shape):
        assert_same(b[k, j, i], a[i, j, k].sqrt())
    assert_same(a, before)


# ---- What the arguments can be ----

# Numbers, and what they have to be converted to.
NUMBERS = [
    (flint(0.5), flint(0.5)),
    (0.5, flint(0.5)),
    (1, flint(1)),
    (True, flint(1)),
    (np.float64(0.5), flint(0.5)),
    (np.float32(0.1), flint(np.float32(0.1))),
    (np.int64(1), flint(1)),
    (np.uint8(1), flint(1)),
    # and arrays
    (flint_array.from_list([0.5, 1]), flint_array.from_list([0.5, 1])),
    (np.array([0.5, 0.1]), flint_array.from_list([0.5, 0.1])),
    (np.array([1, 2]), flint_array.from_list([1, 2])),
    (
        np.array([0.5, 0.1], "f4"),
        flint_array.from_list([np.float32(0.5), np.float32(0.1)]),
    ),
    ([0.5, 1], flint_array.from_list([0.5, 1])),
    ((0.5, 1), flint_array.from_list([0.5, 1])),
    ([[0.5], [1]], flint_array.from_list([[0.5], [1]])),
    ([], flint_array.from_numpy(np.zeros(0))),
    (np.zeros((2, 0)), flint_array.from_numpy(np.zeros((2, 0)))),
    (np.array(0.5), flint_array.from_numpy(np.array(0.5))),
]


@pytest.mark.parametrize("x, converted", NUMBERS)
def test_arguments_are_converted(x, converted):
    assert_same(jef_flint.exp(x), converted.exp())
    assert_same(jef_flint.log(x), converted.log())
    for name in BINARY:
        function = getattr(jef_flint, name)
        assert_same(function(x, 3), getattr(converted, name)(flint(3)))
        assert_same(function(3, x), getattr(flint(3), name)(converted))
        assert_same(getattr(flint(3), name)(x), getattr(flint(3), name)(converted))
        assert_same(function(x, x), getattr(converted, name)(converted))


def test_integers_in_a_float32_or_int_array_follow_from_numpy():
    x = np.array([[1, 2], [3, 4]], dtype="i4")
    assert_same(jef_flint.sqrt(x), flint_array.from_numpy(x).sqrt())
    assert_same(jef_flint.sqrt(x.T), flint_array.from_numpy(x.T).sqrt())


@pytest.mark.parametrize(
    "x", ["1", None, 1j, {1.0}, {1: 2}, range(3), object(), np.array(["a"]), np.array([1j])]
)
def test_unsupported_argument_raises_type_error(x):
    a = flint_array.from_list([1, 2])
    for name in UNARY:
        with pytest.raises(TypeError):
            getattr(jef_flint, name)(x)
    for name in BINARY:
        calls = [(jef_flint, (1, x)), (jef_flint, (x, 1)), (flint(1), (x,)), (a, (x,))]
        for owner, args in calls:
            if name == "log" and x is None and args[-1] is None:
                continue  # no base
            with pytest.raises(TypeError):
                getattr(owner, name)(*args)


def test_type_error_names_the_function():
    with pytest.raises(TypeError, match=r"sin\(\) needs .*not 'str'"):
        jef_flint.sin("1")


def test_int_too_large_raises_overflow_error():
    for x in (10**400, [1, 10**400]):
        with pytest.raises(OverflowError):
            jef_flint.sin(x)


@pytest.mark.parametrize("name", BINARY)
def test_shapes_that_do_not_fit_raise(name):
    a = flint_array.from_list([[1, 2, 3], [4, 5, 6]])
    for b in ([1, 2], [[1], [2], [3]], [], np.array([1.0, 2.0])):
        with pytest.raises(ValueError, match="shape"):
            getattr(jef_flint, name)(a, b)
        with pytest.raises(ValueError, match="shape"):
            getattr(a, name)(b)


def test_base_of_a_logarithm():
    assert_same(jef_flint.log(8, base=2), flint(8).log(2))
    assert_same(flint(8).log(base=2), flint(8).log(2))
    assert_same(jef_flint.log(8, None), flint(8).log())


def test_base_of_a_logarithm_at_zero_and_one():
    everything = interval(-INF, INF)
    for base in (0, 1, 1.0):
        assert_same(jef_flint.log(2, base), everything)
    f = jef_flint.log(2, 0.0)
    assert -0.00094 < f.lb < -0.00093 and 0 <= f.ub < 1e-300
    assert jef_flint.log(1, 1.0) == 0
    a = flint_array.from_list([0, 0.0, 1, interval(1.0, 4.0), 4])
    expected = flint_array.from_list([jef_flint.log(2, base) for base in a])
    assert_same(jef_flint.log(2, a), expected)
    assert math.isnan(jef_flint.log(2, -1).lb)


# ---- The laws of arithmetic ----

LAW_INPUTS = [
    flint(0),
    flint(0.0),
    flint(1),
    flint(-2),
    flint(0.1),
    flint(INF),
    *(interval(*e) for e in [(0.0, 4.0), (-2.0, 0.0), (-1.0, 4.0), (2.0, 3.0)]),
]


def test_laws_of_arithmetic_hold_as_could_be_equal():
    for a, b, c in itertools.product(LAW_INPUTS, repeat=3):
        assert (a / b) * b == a
        assert (a * b) / b == a
        assert a / b == a * (1 / b)
        assert (a + b) + c == a + (b + c)
        assert (a * b) * c == a * (b * c)
        assert a * (b + c) == a * b + a * c
        assert (a + b) / c == a / c + b / c
        assert (a * c) / (b * c) == a / b


def test_laws_of_powers_and_logs_hold_as_could_be_equal():
    for a in LAW_INPUTS:
        assert a / a == 1
        assert a**-2 * a**2 == 1
        assert a**-2 == 1 / a**2
        for b in LAW_INPUTS:
            if a.ub >= 0 and b.ub >= 0:
                assert a.log(b) * b.log() == a.log()
        if a.ub >= 0:
            assert a.sqrt() ** 2 == a
        else:
            # there is no real answer
            assert math.isnan((a.sqrt() ** 2).lb)


# ---- Powers and absolute values ----


# operators take no lists
@pytest.mark.parametrize(
    "x, converted", [n for n in NUMBERS if not isinstance(n[0], (list, tuple))]
)
def test_power_with_a_number_or_array_on_either_side(x, converted):
    three = flint(3)
    assert_same(three**x, three**converted)
    assert_same(x**three, converted**three)
    assert_same(pow(x, three), converted**three)
    if converted.__class__ is flint_array:
        assert_same(x**converted, converted**converted)
        assert_same(converted**x, converted**converted)


def test_integer_powers():
    assert flint(3) ** 2 == 9
    assert flint(-2) ** 3 == -8
    assert 2 ** flint(3) == 8
    assert flint(2) ** -1 == 0.5
    a = flint_array.from_list([-1, 2, 3])
    assert (a**2 == np.array([1, 4, 9])).all()
    a **= 2
    assert (a == np.array([1, 4, 9])).all()


@pytest.mark.parametrize(
    "base, exponent, result",
    [
        (flint(-2), 2.0, 4),
        (flint(0.0), 0.5, 0),
        (flint(-2), flint(0.1) * 30, -8),
    ],
)
def test_powers_at_the_edge_of_the_domain(base, exponent, result):
    assert (base**exponent == result) is True
    a = flint_array.from_list([base, base])
    assert (a**exponent == result).tolist() == [True, True]
    exponents = flint_array.from_list([exponent, exponent])
    assert (base**exponents == result).tolist() == [True, True]
    assert (a**exponents == result).tolist() == [True, True]


def test_powers_of_zero_and_impossible_powers():
    zero = flint(0)
    for exponent in (-1, -1.0, -2, -0.5):
        assert bits(zero**exponent) == bits(1 / zero)
    assert (zero**0.5).lb == 0
    for exponent in (0.5, 1 / 3):
        assert math.isnan((flint(-8) ** exponent).lb)


def test_power_errors():
    a = flint_array.from_list([1, 2])
    for x in (flint(2), a):
        for other in ("1", None, [1, 2], 1j):
            with pytest.raises(TypeError):
                x**other
            with pytest.raises(TypeError):
                other**x
        with pytest.raises(TypeError):
            pow(x, 2, 5)
    with pytest.raises(ValueError, match="shape"):
        a ** flint_array.from_list([1, 2, 3])
    with pytest.raises(OverflowError):
        flint(2) ** 10**400


def test_abs():
    assert bits(abs(interval(-3.0, -2.0))) == bits(interval(2.0, 3.0))
    for f in EDGE_FLINTS:
        if f == f:
            assert abs(f).lb >= 0
    assert_same(abs(EDGE_ARRAY), flint_array.from_list([abs(f) for f in EDGE_FLINTS]))


# ---- Lists ----


def test_list_elements_are_converted_like_scalars():
    items = [1, 0.1, True, flint(0.3), np.float32(0.1), np.int8(3), INF, NAN, 2**60 + 1]
    a = flint_array.from_list(items)
    assert a.shape == (len(items),)
    for f, item in zip(a, items):
        assert_same(f, flint(item))


@pytest.mark.parametrize(
    "x", [[], [[], []], [[[]]], [1], [[1, 2, 3], [4, 5, 6]], [[[1], [2]]], [[[[[[[[5]]]]]]]]]
)
def test_nested_lists_match_numpy(x):
    expected = np.array(x, dtype="i8")
    for a in (flint_array.from_list(x), flint_array.from_list(tuple(x))):
        assert a.shape == expected.shape
        assert np.array_equal(a.lb, expected) and np.array_equal(a.ub, expected)


def test_tuples_at_every_level():
    a = flint_array.from_list(([1, 2], (3, 4)))
    assert a.lb.tolist() == [[1, 2], [3, 4]]


@pytest.mark.parametrize(
    "x",
    [
        [[1, 2], [3]],
        [[1], [2, 3]],
        [1, [2]],
        [[1], 2],
        [[], 1],
        [1, []],
        [[], [1]],
        [[1], []],
        [[], [[]]],
        [[[]], []],
        [[[1]], [2]],
    ],
)
def test_uneven_lists_raise_value_error(x):
    for function in (flint_array.from_list, jef_flint.sin):
        with pytest.raises(ValueError, match="different lengths or depths"):
            function(x)


def test_too_deep_lists_raise_value_error():
    inside_itself = []
    inside_itself.append(inside_itself)
    for x in ([[[[[[[[[1]]]]]]]]], [[[[[[[[[]]]]]]]]], inside_itself):
        with pytest.raises(ValueError, match="at most 8"):
            flint_array.from_list(x)


@pytest.mark.parametrize("array", [np.ones(2), np.array(1.0), flint_array.from_list([1, 2])])
def test_arrays_in_a_list_raise_type_error(array):
    for x in ([array], [array, array], [1, array], [[array]]):
        with pytest.raises(TypeError, match="list of arrays"):
            flint_array.from_list(x)


@pytest.mark.parametrize("item", ["1", None, 1j, {1}, np.bool_(True), np.complex64(1)])
def test_unsupported_list_element_raises_type_error(item):
    with pytest.raises(TypeError):
        flint_array.from_list([1, item])


@pytest.mark.parametrize("x", [1, "12", None, np.ones(2), range(3), {1, 2}])
def test_from_list_takes_only_lists(x):
    with pytest.raises(TypeError, match="needs a list or tuple"):
        flint_array.from_list(x)


def test_operators_take_no_lists():
    a = flint_array.from_list([1, 2])
    for op in (operator.add, operator.sub, operator.mul, operator.truediv, operator.pow):
        with pytest.raises(TypeError):
            op(a, [1, 2])
        with pytest.raises(TypeError):
            op([1, 2], a)


# ---- The module ----


def test_no_name_replaces_a_builtin():
    assert not [n for n in jef_flint.__all__ if n != "__version__" and hasattr(builtins, n)]


def test_every_function_is_exported_and_documented():
    for name in {*UNARY, *BINARY}:
        assert name in jef_flint.__all__
        for owner in (jef_flint, flint, flint_array):
            assert len(getattr(owner, name).__doc__) > 10


def test_numpy_functions_still_raise():
    for x in (flint(1), flint_array.from_list([1, 2])):
        for function in (np.sin, np.sqrt, np.arctan2):
            args = (x, x) if function is np.arctan2 else (x,)
            with pytest.raises(TypeError):
                function(*args)
