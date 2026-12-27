import math
import operator
import random
import sys
from fractions import Fraction

import numpy as np
import pytest

from jef_flint import flint, flint_array

TINY = math.ulp(0.0)  # the smallest positive float, 5e-324
MAX = sys.float_info.max
OPERATORS = [operator.add, operator.sub, operator.mul, operator.truediv]
COMPARISONS = [operator.eq, operator.lt, operator.le, operator.gt, operator.ge]


def bounds(f):
    return f.lb, f.ub


def interval(lb, ub):
    return flint_array.from_bounds(np.array(float(lb)), np.array(float(ub)))[()]


def contains(f, exact):
    """Whether the exact (Fraction or int) value lies in f, without rounding."""
    if math.isnan(f.lb) or math.isnan(f.ub):
        return False
    above = f.lb == -math.inf or (f.lb != math.inf and Fraction(f.lb) <= exact)
    below = f.ub == math.inf or (f.ub != -math.inf and exact <= Fraction(f.ub))
    return above and below


# ---- Truth value ----


@pytest.mark.parametrize(
    "f, expected",
    [
        (flint(0), False),
        (flint(0.0), False),
        (flint(-0.0), False),
        (flint(0.1) * 3 - flint(0.3), False),
        (interval(-1, 4), False),
        (interval(0, 4), False),
        (interval(-2, 0), False),
        (1 / flint(0), False),
        (flint(1), True),
        (flint(-0.5), True),
        (flint(1e-300), True),
        (interval(TINY, 1), True),
        (flint(math.inf), True),
        (flint(math.nan), True),
    ],
)
def test_truth_value_is_whether_it_differs_from_zero(f, expected):
    assert bool(f) is (f != 0) is expected
    assert (not f) is (not expected)


def test_truth_value_guards_a_division():
    for b in (flint(0), flint(0.0), interval(-1, 1), 1 / flint(0), flint(3)):
        if b:
            assert math.isfinite((1 / b).lb) and math.isfinite((1 / b).ub)
        else:
            assert b == 0


# ---- Construction ----


def test_float_is_widened_by_one_ulp():
    assert bounds(flint(1.5)) == (
        math.nextafter(1.5, -math.inf),
        math.nextafter(1.5, math.inf),
    )


def test_small_int_is_exact():
    assert bounds(flint(3)) == (3.0, 3.0)


def test_bool_is_an_int():
    assert bounds(flint(True)) == (1.0, 1.0)


def test_flint_of_a_flint_keeps_the_bounds():
    assert bounds(flint(flint(0.1))) == bounds(flint(0.1))


@pytest.mark.parametrize("value", ["1", None, 1j, Fraction(1, 2)])
def test_unsupported_value_raises_type_error(value):
    with pytest.raises(TypeError):
        flint(value)


def test_missing_value_raises_type_error():
    with pytest.raises(TypeError):
        flint()


@pytest.mark.parametrize("name", ["lb", "ub", "other"])
def test_is_immutable(name):
    f = flint(1)
    with pytest.raises(AttributeError):
        setattr(f, name, 2.0)


# ---- Arithmetic ----


def test_the_reason_flint_exists():
    assert 0.2 * 3 != 0.6
    assert flint(0.2) * 3 == flint(0.6)


@pytest.mark.parametrize("op", OPERATORS)
@pytest.mark.parametrize("number", [3, 0.7, -2.5])
def test_plain_number_on_either_side(op, number):
    f = flint(0.3)
    assert bounds(op(f, number)) == bounds(op(f, flint(number)))
    assert bounds(op(number, f)) == bounds(op(flint(number), f))


def test_negation_swaps_the_bounds():
    f = flint(0.1)
    assert bounds(-f) == (-f.ub, -f.lb)


@pytest.mark.parametrize("op", OPERATORS)
def test_unsupported_operand_raises_type_error(op):
    with pytest.raises(TypeError):
        op(flint(1), "1")
    with pytest.raises(TypeError):
        op("1", flint(1))


# ---- Containment ----


def random_number(rng, exponent=150):
    """A float of any size up to 10**±exponent, or an int up to 2**80."""
    sign = rng.choice([-1, 1])
    if rng.random() < 0.3:
        return sign * rng.randint(1, 2 ** rng.randint(1, 80))
    return sign * rng.uniform(1, 10) * 10.0 ** rng.randint(-exponent, exponent - 1)


@pytest.mark.parametrize("op", OPERATORS)
def test_random_results_are_contained(op):
    rng = random.Random(20261225)
    for _ in range(2000):
        a, b = random_number(rng), random_number(rng)
        exact = op(Fraction(a), Fraction(b))
        assert contains(op(flint(a), b), exact), (a, b)
        assert contains(op(a, flint(b)), exact), (a, b)


def test_random_chains_are_contained():
    rng = random.Random(20261225)
    for _ in range(500):
        start = random_number(rng, exponent=20)
        f, exact, steps = flint(start), Fraction(start), [start]
        for _ in range(5):
            op, x = rng.choice(OPERATORS), random_number(rng, exponent=20)
            f, exact = op(f, x), op(exact, Fraction(x))
            steps.append((op.__name__, x))
            assert contains(f, exact), steps


def test_underflow_is_contained():
    product = flint(1e-300) * 1e-300
    assert contains(product, Fraction(1e-300) ** 2)


@pytest.mark.parametrize("i", [2**53, -(2**53)])
def test_largest_exact_ints(i):
    assert bounds(flint(i)) == (float(i), float(i))


@pytest.mark.parametrize(
    "i", [2**53 + 1, -(2**53) - 1, 2**63, -(2**63), 2**64 + 1, 10**300, -(10**300)]
)
def test_large_ints_are_contained(i):
    assert contains(flint(i), i)
    assert flint(i).lb < flint(i).ub


def test_int_too_big_for_a_float_raises_overflow_error():
    with pytest.raises(OverflowError):
        flint(10**400)
    with pytest.raises(OverflowError):
        flint(1) + 10**400
    with pytest.raises(OverflowError):
        flint(1) == 10**400


def test_a_difference_can_contain_zero():
    d = flint(1.0) - 1.0
    assert contains(d, 0)
    assert contains(d, Fraction(1e-20))


def test_division_by_interval_containing_zero_is_contained():
    d = flint(1.0) - 1.0
    assert contains(1.0 / d, 1 / Fraction(1e-20))


def test_overflow_is_contained():
    assert contains(flint(1e308) * 10.0, Fraction(1e308) * 10)


# ---- Comparison ----


def results(a, b):
    return [op(a, b) for op in COMPARISONS]  # ==, <, <=, >, >=


def test_overlapping_intervals_are_equal():
    a, b = flint(0.2) * 3, flint(0.6)
    assert bounds(a) != bounds(b)
    assert results(a, b) == [True, False, True, False, True]
    assert not a != b


def test_separate_intervals_are_ordered():
    assert results(flint(1), flint(2)) == [False, True, True, False, False]
    assert results(flint(2), flint(1)) == [False, False, False, True, True]
    assert flint(1) != flint(2)


def test_comparison_with_plain_numbers():
    assert results(flint(1), 2) == [False, True, True, False, False]
    assert results(2.0, flint(1)) == [False, False, False, True, True]
    assert flint(0.1) == 0.1
    assert 0.1 == flint(0.1)


def test_comparison_with_unsupported_types():
    assert not flint(1) == "1"
    assert flint(1) != "1"
    for op in COMPARISONS[1:]:
        with pytest.raises(TypeError):
            op(flint(1), "1")


def test_nan_is_never_equal_or_ordered():
    nan = flint(math.nan)
    for other in [nan, flint(1), 1.0]:
        assert results(nan, other) == [False] * 5
        assert results(other, nan) == [False] * 5
        assert nan != other


# ---- Edge values: what the core does ----


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_float_zero_is_widened(zero):
    assert bounds(flint(zero)) == (-TINY, TINY)


def test_infinity_means_too_big_for_a_float():
    inf = flint(math.inf)
    assert bounds(inf) == (MAX, math.inf)
    assert bounds(flint(-math.inf)) == (-math.inf, -MAX)
    assert -inf < flint(1) < inf
    assert inf == flint(MAX)


def test_infinity_minus_infinity_is_everything():
    inf = flint(math.inf)
    assert bounds(inf - inf) == (-math.inf, math.inf)


def test_infinity_times_zero_is_zero():
    assert bounds(flint(math.inf) * 0) == (-TINY, TINY)


def test_division_by_zero():
    for f in [flint(1) / 0, flint(1) / 0.0, flint(0) / 0, 1 / flint(0)]:
        assert bounds(f) == (-math.inf, math.inf)
    f = flint(math.nan) / 0
    assert math.isnan(f.lb) and math.isnan(f.ub)


def test_zero_divided_by_an_interval_around_zero_is_zero():
    for f in [flint(0) / 0.0, flint(0) / (flint(0.1) * 3 - flint(0.3))]:
        assert bounds(f) == (-TINY, TINY)


def test_divisor_that_ends_at_zero_gives_one_side():
    # the square of an interval around 0 is nowhere negative
    f = 1 / (flint(0.1) * 3 - flint(0.3)) ** 2
    assert f.lb > 1e30 and f.ub == math.inf


def test_everything_times_zero_is_everything():
    assert bounds((flint(1) / 0) * 0) == (-math.inf, math.inf)


# ---- repr and hash ----


@pytest.mark.parametrize(
    "f, text",
    [
        (lambda: flint(0.2), "0.2"),
        (lambda: flint(1e300), "1e300"),
        (lambda: flint(0.2) * 3, "0.6"),
        (lambda: flint(-0.2), "-0.2"),
        (lambda: flint(-0.2) * 3, "-0.6"),
        (lambda: flint(-3), "-3.0"),
        (lambda: flint(0), "0"),
        (lambda: flint(0.0), "0"),
        (lambda: flint(math.nan), "NaN"),
        (lambda: flint(math.inf), "+/-inf"),
        (lambda: flint(-math.inf), "+/-inf"),
    ],
)
def test_repr_is_the_shortest_number_inside(f, text):
    assert repr(f()) == text
    assert str(f()) == text


def test_repr_of_a_negative_is_as_short():
    assert repr(flint(-1.5)) == "-1.5"


def test_repr_of_a_negative_is_inside():
    f = flint(-1.5)
    assert f.lb <= float(repr(f)) <= f.ub


def test_is_not_hashable():
    with pytest.raises(TypeError):
        hash(flint(1))
    with pytest.raises(TypeError):
        {flint(1)}


# ---- numpy scalars ----


@pytest.mark.parametrize("dtype", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"])
def test_numpy_integers_are_like_ints(dtype):
    info = np.iinfo(dtype)
    for value in [int(info.min), 0, 7, int(info.max)]:
        assert bounds(flint(np.dtype(dtype).type(value))) == bounds(flint(value))


def test_numpy_float64_is_like_a_float():
    assert bounds(flint(np.float64(0.1))) == bounds(flint(0.1))


def test_numpy_float32_is_widened_by_a_float32_ulp():
    x = np.float32(0.1)
    down, up = np.nextafter(x, np.float32(-1)), np.nextafter(x, np.float32(1))
    assert bounds(flint(x)) == (float(down), float(up))
    assert contains(flint(x), Fraction(1, 10))


@pytest.mark.parametrize(
    "value",
    [
        np.True_,
        np.float16(1),
        np.longdouble(1),
        np.complex64(1),
        np.str_("1"),
        np.timedelta64(1, "s"),
        np.array(1.0),
        np.array([1.0]),
    ],
    ids=lambda x: type(x).__name__,
)
def test_other_numpy_values_raise_type_error(value):
    with pytest.raises(TypeError):
        flint(value)


def test_flint_times_ndarray_is_a_flint_array():
    x = np.array([1.0, 2.0])
    for result in [x * flint(2), flint(2) * x]:
        assert type(result) is flint_array
        assert (result == np.array([2.0, 4.0])).all()
