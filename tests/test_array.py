import ctypes
import gc
import math
import operator
import random
import threading
from fractions import Fraction

import numpy as np
import pytest

from jef_flint import flint, flint_array

INF, NAN = math.inf, math.nan
MAX = np.finfo("f8").max
OPERATORS = [operator.add, operator.sub, operator.mul, operator.truediv]
COMPARISONS = [
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
]
INTS = ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"]


def bits(x):
    """The bits of a float array, with every NaN made the same."""
    x = np.array(x, dtype="f8")
    x[np.isnan(x)] = NAN
    return x.view("u8").tolist() if x.ndim else x.item().hex()


def assert_same(a, b):
    """Check that two flint arrays have the same shape and bounds, bit for bit."""
    assert type(a) is flint_array and type(b) is flint_array
    assert a.shape == b.shape
    assert bits(a.lb) == bits(b.lb)
    assert bits(a.ub) == bits(b.ub)


def from_flints(flints, shape):
    """An array of the given flints, in row-major order."""
    flints = list(flints)
    lb = np.array([f.lb for f in flints], dtype="f8").reshape(shape)
    ub = np.array([f.ub for f in flints], dtype="f8").reshape(shape)
    return flint_array.from_bounds(lb, ub)


def flints(a):
    """The elements of a flint array, in row-major order."""
    return [a[index] for index in np.ndindex(a.shape)]


def counting(shape):
    """A numpy array of 0, 1, 2, ... and the flint array of the same numbers."""
    x = np.arange(math.prod(shape), dtype="i8").reshape(shape)
    return x, flint_array.from_numpy(x)


def assert_holds(a, x):
    """Check that a flint array holds exactly the numbers of a numpy array."""
    assert type(a) is flint_array
    assert a.shape == x.shape
    assert np.array_equal(a.lb, x) and np.array_equal(a.ub, x)


# ---- from_numpy ----


FLOATS = [0.0, -0.0, 0.1, -2.5, 1e30, 3.4e38, INF, -INF, NAN]


def test_float64_follows_the_scalar():
    x = np.array(FLOATS)
    assert_same(flint_array.from_numpy(x), from_flints(map(flint, FLOATS), (9,)))


def test_float32_is_widened_by_a_float32_ulp():
    x = np.array(FLOATS, dtype="f4")
    a = flint_array.from_numpy(x)
    with np.errstate(over="ignore"):
        lb = np.nextafter(x, np.float32(-INF))
        ub = np.nextafter(x, np.float32(INF))
    assert bits(a.lb) == bits(lb) and bits(a.ub) == bits(ub)
    assert a[2].lb < 0.1 < a[2].ub


@pytest.mark.parametrize("dtype", INTS)
def test_every_integer_dtype(dtype):
    info = np.iinfo(dtype)
    values = [int(info.min), 0, 1, 100, int(info.max)]
    a = flint_array.from_numpy(np.array(values, dtype=dtype))
    assert_same(a, from_flints(map(flint, values), (5,)))
    for f, value in zip(a, values):
        assert Fraction(f.lb) <= value <= Fraction(f.ub)
        assert (f.lb == f.ub) == (abs(value) <= 2**53)


@pytest.mark.parametrize("dtype", ["f4", "f8", *INTS])
def test_every_memory_layout(dtype):
    x = np.arange(24, dtype=dtype).reshape(2, 3, 4)
    plain = flint_array.from_numpy(x)
    unaligned = np.frombuffer(b"\0" + x.tobytes(), dtype=dtype, offset=1)
    unaligned = unaligned.reshape(x.shape)
    assert np.dtype(dtype).itemsize == 1 or not unaligned.flags.aligned
    for y in [
        x.astype(x.dtype.newbyteorder(">")),
        x.astype(x.dtype.newbyteorder("<")),
        np.asfortranarray(x),
        unaligned,
        x.view(type("Sub", (np.ndarray,), {})),
    ]:
        assert_same(flint_array.from_numpy(y), plain)
    for part in [np.s_[::-1, :, ::-2], np.s_[:, 1], np.s_[..., 0]]:
        y = x[part]
        assert_same(flint_array.from_numpy(y), flint_array.from_numpy(y.copy()))
    assert_same(flint_array.from_numpy(x.T), plain.T)


def test_from_numpy_copies():
    x = np.array([1, 2, 3])
    a = flint_array.from_numpy(x)
    x[0] = 100
    assert_holds(a, np.array([1, 2, 3]))


def test_zero_dimensional_and_empty():
    a = flint_array.from_numpy(np.array(3))
    assert (a.shape, a.ndim, a.size) == ((), 0, 1)
    assert (a.lb.shape, a.lb.item()) == ((), 3.0)
    for dtype in ["f4", "f8", "i4", "u8"]:
        for shape in [(0,), (2, 0), (0, 3)]:
            a = flint_array.from_numpy(np.zeros(shape, dtype=dtype))
            assert (a.shape, a.size, a.lb.shape) == (shape, 0, shape)


@pytest.mark.parametrize(
    "x",
    [
        np.array([True]),
        np.array([1], dtype="f2"),
        np.array([1], dtype="g"),
        np.array([1j]),
        np.array([1, None]),
        np.array(["1"]),
        np.array([1], dtype="M8[s]"),
        np.array([1], dtype="m8[s]"),
        np.zeros(1, dtype=[("a", "f8")]),
        np.ma.masked_array([1.0, 2.0], [True, False]),
        np.float64(1),
        [1.0, 2.0],
        1.0,
        flint(1),
        None,
    ],
    ids=lambda x: f"{type(x).__name__}-{getattr(x, 'dtype', '')}",
)
def test_unsupported_input_raises_type_error(x):
    with pytest.raises(TypeError):
        flint_array.from_numpy(x)
    with pytest.raises(TypeError):
        flint_array.from_bounds(x, x)


def test_at_most_eight_dimensions():
    assert flint_array.from_numpy(np.zeros([1] * 8)).ndim == 8
    x = np.zeros([1] * 9)
    with pytest.raises(ValueError, match="at most 8"):
        flint_array.from_numpy(x)
    with pytest.raises(ValueError, match="at most 8"):
        flint_array.from_bounds(x, x)
    with pytest.raises(ValueError, match="at most 8"):
        flint_array.from_numpy(np.zeros(1)).reshape([1] * 9)


@pytest.mark.parametrize("args", [(), ([1.0],), (np.zeros(2),), (1, 2)])
def test_calling_the_class_names_the_constructors(args):
    with pytest.raises(TypeError, match="from_numpy.*from_bounds"):
        flint_array(*args)


# ---- from_bounds ----


def test_bounds_round_trip():
    lb = np.array([[1.0, -INF, -INF, MAX], [NAN, -0.0, 0.1, -3.0]])
    ub = np.array([[1.0, INF, -MAX, INF], [NAN, 0.0, 0.2, -2.0]])
    a = flint_array.from_bounds(lb, ub)
    assert bits(a.lb) == bits(lb) and bits(a.ub) == bits(ub)
    assert_same(flint_array.from_bounds(a.lb, a.ub), a)
    assert_same(flint_array.from_bounds(a.T.lb, a.T.ub), a.T)


def test_float32_and_big_endian_bounds_are_exact():
    lb, ub = np.array([0.1, 2.0], dtype="f4"), np.array([0.2, 3.0], dtype=">f8")
    a = flint_array.from_bounds(lb, ub)
    assert bits(a.lb) == bits(lb) and a.ub.tolist() == [0.2, 3.0]


@pytest.mark.parametrize(
    "lb, ub", [(2, 1), (NAN, 1), (1, NAN), (INF, INF), (-INF, -INF), (INF, -INF)]
)
def test_bounds_that_are_not_an_interval(lb, ub):
    with pytest.raises(ValueError, match="interval"):
        flint_array.from_bounds(np.array([0.0, lb]), np.array([0.0, ub]))


def test_bounds_of_different_shape_or_integers():
    with pytest.raises(ValueError, match=r"\(2, 3\) and \(3,\)"):
        flint_array.from_bounds(np.zeros((2, 3)), np.zeros(3))
    for lb, ub in [("i8", "f8"), ("f8", "i8")]:
        with pytest.raises(TypeError, match="float64 or float32"):
            flint_array.from_bounds(np.zeros(2, lb), np.zeros(2, ub))


# ---- Export ----


def address(x):
    return x.__array_interface__["data"][0]


def test_exports_share_memory():
    _, a = counting((3, 4))
    assert address(a.lb) == address(a.lb)
    assert address(a.ub) == address(a.ub)
    assert address(a.lb) != address(a.ub)
    assert a.lb.dtype == np.float64 and a.lb.flags.c_contiguous


def test_exports_are_read_only():
    _, a = counting((3, 4))
    for x in [a.lb, a.ub]:
        assert not x.flags.writeable
        with pytest.raises(ValueError):
            x[0, 0] = 1
        with pytest.raises(ValueError):
            x.flags.writeable = True
        with pytest.raises(AttributeError):
            a.lb = x


def test_exports_outlive_the_array():
    x, a = counting((100, 100))
    lb, row = a.lb, a.ub[50]
    del a
    gc.collect()
    others = [np.full((100, 100), -1.0) for _ in range(20)]
    assert np.array_equal(lb, x) and np.array_equal(row, x[50])
    del others


def test_exports_are_snapshots():
    x, a = counting((3, 4))
    lb, ub = a.lb, a.ub
    a[0] = -1
    assert np.array_equal(lb, x) and np.array_equal(ub, x)
    assert a.lb[0].tolist() == [-1] * 4
    # the write copied the data once; without an export it happens in place
    del lb, ub
    place = address(a.lb)
    a[1] = -2
    assert address(a.lb) == place


def test_buffer_requests():
    _, a = counting((2, 3))
    exporter = a.lb.base.obj
    view = memoryview(exporter)
    assert (view.format, view.shape, view.strides) == ("d", (2, 3), (24, 8))
    assert view.readonly and view.contiguous
    assert bytes(exporter) == a.lb.tobytes()
    with pytest.raises(TypeError):
        view[0, 0] = 1
    view.release()
    get_buffer = ctypes.pythonapi.PyObject_GetBuffer
    get_buffer.argtypes = [ctypes.py_object, ctypes.c_void_p, ctypes.c_int]
    memory = ctypes.create_string_buffer(256)  # larger than a Py_buffer
    writable, fortran_order = 0x1, 0x40 | 0x10 | 0x8
    with pytest.raises(BufferError, match="read-only"):
        get_buffer(exporter, memory, writable)
    with pytest.raises(BufferError, match="row-major"):
        get_buffer(exporter, memory, fortran_order)


def test_conversion_to_numpy_raises():
    _, a = counting((2,))
    for convert in [
        np.asarray,
        np.array,
        lambda a: np.asarray(a, dtype="f8"),
        lambda a: np.array([a, a]),
        np.sin,
        lambda a: np.add(np.zeros(2), a),
    ]:
        with pytest.raises(TypeError):
            convert(a)
    with pytest.raises(TypeError, match=r"\.lb and \.ub"):
        np.asarray(a)


def test_numpy_array_cannot_hold_flints():
    x, a = counting((2,))
    with pytest.raises(TypeError):
        x += a
    with pytest.raises(TypeError):
        x[:] = a
    x = x + a
    assert type(x) is flint_array


# ---- Indexing, against numpy ----


def random_shape(rng):
    return tuple(rng.randint(0, 5) for _ in range(rng.randint(0, 4)))


def random_index(rng, shape):
    """A valid index: integers and slices for some axes, and maybe a '...'."""
    count = rng.randint(0, len(shape))
    split = rng.randint(0, count) if rng.random() < 0.4 else None
    axes = list(shape[:count])
    if split is not None and count > split:
        axes[split:] = shape[len(shape) - (count - split) :]
    items = []
    for dim in axes:
        if dim and rng.random() < 0.4:
            i = rng.randrange(-dim, dim)
            items.append(rng.choice([int, np.int8, np.int64])(i))
        else:
            ends = [None, *range(-dim - 2, dim + 3)]
            steps = [None, -3, -2, -1, 1, 2, 3, 10**30, -(10**30)]
            items.append(slice(rng.choice(ends), rng.choice(ends), rng.choice(steps)))
    if split is not None:
        items.insert(split, ...)
    return items[0] if len(items) == 1 and rng.random() < 0.5 else tuple(items)


def test_random_indices_match_numpy():
    rng = random.Random(20261226)
    kinds = set()
    for _ in range(5000):
        shape = random_shape(rng)
        x, a = counting(shape)
        index = random_index(rng, shape)
        expected, result = x[index], a[index]
        kinds.add(type(result))
        if isinstance(expected, np.ndarray):
            assert_holds(result, expected)
        else:
            assert type(result) is flint
            assert (result.lb, result.ub) == (expected, expected)
    assert kinds == {flint, flint_array}


def test_random_assignments_match_numpy():
    rng = random.Random(20261227)
    for _ in range(5000):
        shape = random_shape(rng)
        x, a = counting(shape)
        index = random_index(rng, shape)
        selected = np.shape(x[index])
        new = np.arange(1000, 1000 + math.prod(selected)).reshape(selected)
        kind = rng.randrange(4)
        if kind == 0:
            x[index] = a[index] = -7
        elif kind == 1:
            x[index], a[index] = -7, flint(-7)
        elif kind == 2:
            x[index] = a[index] = new
        else:
            x[index], a[index] = new, flint_array.from_numpy(new)
        assert_holds(a, x)


@pytest.mark.parametrize(
    "index",
    [
        3,
        -4,
        (0, 4),
        (0, -5),
        10**30,
        -(10**30),
        (0, 0, 0),
        (0, 0, 0, ...),
        (..., ...),
        None,
        (0, None),
        True,
        np.True_,
        [0, 1],
        np.array(0),
        np.array([0, 1]),
        np.zeros((3, 4), dtype=bool),
        1.0,
        "a",
    ],
    ids=repr,
)
def test_bad_index_raises_index_error(index):
    x, a = counting((3, 4))
    with pytest.raises(IndexError):
        a[index]
    with pytest.raises(IndexError):
        a[index] = 1
    assert_holds(a, x)


def test_index_that_uses_the_array():
    x, a = counting((3, 4))

    class Index:
        def __index__(self):
            a[0, 0] = 99
            return 1

    assert_holds(a[Index()], x[1])
    a[Index()] = 5
    assert a.lb.tolist() == [[99, 1, 2, 3], [5] * 4, [8, 9, 10, 11]]


def test_error_of_an_index_is_kept():
    class Index:
        def __index__(self):
            raise RuntimeError("mine")

    with pytest.raises(RuntimeError, match="mine"):
        counting((3,))[1][Index()]


def test_zero_step_raises_value_error():
    _, a = counting((3,))
    with pytest.raises(ValueError):
        a[::0]


def test_ellipsis_keeps_a_zero_dimensional_array():
    _, a = counting((2, 3))
    assert type(a[1, 2]) is flint
    assert type(a[1, 2, ...]) is flint_array and a[1, 2, ...].shape == ()
    zero = a[1, 2, ...]
    assert type(zero[()]) is flint and type(zero[...]) is flint_array


def test_slices_are_copies():
    x, a = counting((3, 4))
    row, everything = a[1], a[...]
    row[0] = -1
    everything[:] = -1
    assert_holds(a, x)


# ---- Assignment ----


def test_assigning_an_array_to_itself():
    x, a = counting((3, 4))
    a[:] = a
    assert_holds(a, x)
    a[::-1] = a
    assert_holds(a, x[::-1])
    a[1:] = a[:-1]
    assert_holds(a, x[[2, 2, 1]])


def test_augmented_assignment():
    x, a = counting((3, 4))
    a[:, 0] += 1
    same = a
    a += 1
    assert a is not same
    assert a[2, 0] == 10 and same[2, 0] == 9
    assert same[2, 1] == 9


def test_assignment_follows_the_scalar():
    a = flint_array.from_numpy(np.zeros(7))
    values = [0.1, 3, True, flint(0.3) * 3, np.float32(0.1), np.uint8(7), 2**70]
    for i, value in enumerate(values):
        a[i] = value
    assert_same(a, from_flints(map(flint, values), (7,)))


@pytest.mark.parametrize(
    "value, error",
    [
        (np.zeros(3), ValueError),
        (np.zeros((2, 4)), ValueError),
        (np.zeros(0), ValueError),
        (np.array([True] * 4), TypeError),
        (np.zeros([1] * 9), ValueError),
        ([1, 2, 3, 4], TypeError),
        ("1", TypeError),
        (None, TypeError),
        (np.True_, TypeError),
        (10**400, OverflowError),
    ],
    ids=repr,
)
def test_failed_assignment_changes_nothing(value, error):
    x, a = counting((3, 4))
    place = address(a.lb)
    with pytest.raises(error):
        a[1] = value
    assert_holds(a, x)
    assert address(a.lb) == place


def test_deleting_an_element_raises():
    _, a = counting((3,))
    with pytest.raises((TypeError, NotImplementedError)):
        del a[0]


def test_threads_can_share_an_array():
    a = flint_array.from_numpy(np.zeros(200_000))
    x = np.zeros(200_000, dtype=">i4")  # slow to convert
    errors = []

    def work(value):
        try:
            for _ in range(20):
                a[:] = value
                a + x
                lb = a.lb
                assert (lb == lb[0]).all()
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


# ---- Shape ----


def test_random_reshapes_match_numpy():
    rng = random.Random(20261228)
    for _ in range(500):
        old = [rng.randint(1, 4) for _ in range(rng.randint(0, 4))]
        x, a = counting(old)
        new = rng.sample(old, len(old)) + [1] * rng.randint(0, 2)
        if new and rng.random() < 0.5:
            new[rng.randrange(len(new))] = -1
        expected = x.reshape(new)
        assert_holds(a.reshape(tuple(new)), expected)
        assert_holds(a.reshape(new), expected)
        assert_holds(a.reshape(*new), expected)
        assert_holds(a.T, x.T)
        assert (a.shape, a.ndim, a.size) == (x.shape, x.ndim, x.size)


def test_reshape_of_empty():
    _, a = counting((0, 3))
    assert a.reshape(3, 0).shape == (3, 0)
    assert a.reshape(3, -1).shape == (3, 0)


@pytest.mark.parametrize(
    "shape", [(5,), (-1, 5), (-1, -1), (-2, -3), (0, -1), (2, 3, 0), (2**40, 2**40)]
)
def test_bad_reshape_raises_value_error(shape):
    _, a = counting((2, 3))
    with pytest.raises(ValueError):
        a.reshape(shape)


def test_reshape_needs_integers():
    _, a = counting((2, 3))
    for shape in ["6", 6.0, None, (2.0, 3)]:
        with pytest.raises(TypeError):
            a.reshape(shape)


def test_reshape_and_transpose_copy():
    x, a = counting((2, 3))
    a.reshape(6)[0] = -1
    a.T[0, 0] = -1
    assert_holds(a, x)


def test_len_and_iteration_match_numpy():
    for shape in [(3,), (3, 2), (0, 2), (2, 0)]:
        x, a = counting(shape)
        assert len(a) == len(x) == len(list(a))
        for f, y in zip(a, x):
            if y.ndim:
                assert_holds(f, y)
            else:
                assert type(f) is flint and f.lb == f.ub == y
    _, a = counting(())
    with pytest.raises(TypeError):
        len(a)
    with pytest.raises(TypeError):
        iter(a)


def test_iteration_sees_the_array_as_it_was():
    _, a = counting((3,))
    seen = []
    for f in a:
        a[:] = -1
        seen.append(f.lb)
    assert seen == [0, 1, 2]


@pytest.mark.parametrize("shape", [(), (1,), (1, 1), (3,), (0,)])
def test_truth_value_raises(shape):
    with pytest.raises(ValueError):
        bool(counting(shape)[1])


def test_is_not_hashable():
    with pytest.raises(TypeError):
        hash(counting((2,))[1])


def test_repr():
    a = flint_array.from_numpy(np.array([[1.0, 2.5], [-3.0, 0.1]]))
    assert repr(a) == str(a) == "[[1.0, 2.5], [-3.0, 0.1]]"
    assert repr(a[0, 0, ...]) == "1.0"
    assert repr(a[:0]) == "[]"
    assert repr(counting((100,))[1]).count(",") == 99
    assert repr(counting((101,))[1]) == "<flint_array of shape (101,)>"
    assert repr(counting((1000, 1000))[1]) == "<flint_array of shape (1000, 1000)>"


# ---- Arithmetic ----


EDGES = [
    (1.0, 2.0),
    (0.1, 0.3),
    (-2.0, -1.0),
    (-1.0, 3.0),
    (0.0, 0.0),
    (-0.0, 1.0),
    (-1.0, 0.0),
    (MAX, INF),
    (-INF, -MAX),
    (-INF, INF),
    (NAN, NAN),
]


def edges(shift=0):
    """33 flints with edge values, in an array of shape (3, 11)."""
    pairs = np.array([EDGES[(i + shift) % 11] for i in range(33)])
    return flint_array.from_bounds(*pairs.T).reshape(3, 11)


@pytest.mark.parametrize("op", OPERATORS)
def test_arithmetic_matches_the_scalar(op):
    a = edges()
    for shift in range(11):
        b = edges(shift)
        pairs = zip(flints(a), flints(b))
        assert_same(op(a, b), from_flints([op(f, g) for f, g in pairs], a.shape))
        g = b[0, 0]
        assert_same(op(a, g), from_flints([op(f, g) for f in flints(a)], a.shape))
        assert_same(op(g, a), from_flints([op(g, f) for f in flints(a)], a.shape))


NUMBERS = [3, -0.7, True, 2**60 + 1, np.float64(0.7), np.float32(0.7), np.int8(-3)]
NUMBERS += [np.uint64(2**64 - 1), np.int64(2**53 + 1)]


@pytest.mark.parametrize("op", OPERATORS + COMPARISONS)
@pytest.mark.parametrize("number", NUMBERS, ids=lambda n: f"{type(n).__name__}-{n}")
def test_numbers_on_either_side(op, number):
    a, f = edges(), flint(0.7)
    same = assert_same if op in OPERATORS else assert_same_bools
    same(op(a, number), op(a, flint(number)))
    same(op(number, a), op(flint(number), a))
    for result, expected in [
        (op(f, number), op(f, flint(number))),
        (op(number, f), op(flint(number), f)),
    ]:
        assert type(result) is type(expected)
        if op in OPERATORS:
            assert (result.lb, result.ub) == (expected.lb, expected.ub)
        else:
            assert result is expected


def assert_same_bools(a, b):
    assert type(a) is np.ndarray and a.dtype == bool
    assert a.shape == b.shape and a.tolist() == b.tolist()


@pytest.mark.parametrize("op", OPERATORS + COMPARISONS)
@pytest.mark.parametrize("dtype", ["f8", ">f8", "f4", "i4", "u8"])
def test_ndarrays_on_either_side(op, dtype):
    a = edges()
    x = np.asfortranarray(np.arange(33).reshape(3, 11).astype(dtype))
    b = flint_array.from_numpy(x)
    same = assert_same if op in OPERATORS else assert_same_bools
    same(op(a, x), op(a, b))
    same(op(x, a), op(b, a))
    f = flint(0.7)
    same(op(f, x), op(f, b))
    same(op(x, f), op(b, f))


def random_float(rng):
    return rng.choice([-1, 1]) * rng.uniform(1, 10) * 10.0 ** rng.randint(-150, 149)


@pytest.mark.parametrize("op", OPERATORS)
def test_random_results_contain_the_exact_result(op):
    rng = random.Random(20261229)
    x = np.array([random_float(rng) for _ in range(3000)]).reshape(3, 1000)
    y = np.array([random_float(rng) for _ in range(3000)]).reshape(3, 1000)
    a, b = flint_array.from_numpy(x), flint_array.from_numpy(y)
    for result in [op(a, b), op(a, y), op(x, b), op(a[:, ::-1], y[:, ::-1])[:, ::-1]]:
        lower, upper = result.lb.ravel().tolist(), result.ub.ravel().tolist()
        for p, q, lb, ub in zip(x.ravel(), y.ravel(), lower, upper):
            exact = op(Fraction(float(p)), Fraction(float(q)))
            assert lb == -INF or Fraction(lb) <= exact
            assert ub == INF or exact <= Fraction(ub)


def test_negation():
    a = edges()
    assert_same(-a, from_flints([-f for f in flints(a)], a.shape))


def test_the_reason_flint_exists():
    x = np.array([0.2, 0.1])
    a = flint_array.from_numpy(x)
    assert (x * 3 != np.array([0.6, 0.3])).any()
    assert (a * 3 == np.array([0.6, 0.3])).all()


def test_arithmetic_leaves_the_operands_alone():
    x, a = counting((3, 4))
    a + a, a * 2, -a, a - x
    assert_holds(a, x)


@pytest.mark.parametrize("op", OPERATORS + COMPARISONS)
def test_different_shapes_raise(op):
    _, a = counting((2, 3))
    for shape in [(2,), (3, 2), (3, 3), (0,), (6,)]:
        x, b = counting(shape)
        for left, right in [(a, b), (b, a), (a, x), (x, a)]:
            with pytest.raises(ValueError, match=r"the shapes don't fit together: \("):
                op(left, right)


@pytest.mark.parametrize("op", OPERATORS)
@pytest.mark.parametrize("other", ["1", None, [1, 2, 3], 1j, Fraction(1)], ids=repr)
def test_unsupported_operand_raises_type_error(op, other):
    _, a = counting((3,))
    with pytest.raises(TypeError):
        op(a, other)
    with pytest.raises(TypeError):
        op(other, a)


@pytest.mark.parametrize("op", OPERATORS + COMPARISONS)
@pytest.mark.parametrize(
    "other",
    [np.True_, np.float16(1), np.longdouble(1), np.complex128(1), np.array([True] * 3)],
    ids=lambda x: f"{type(x).__name__}-{x.dtype}",
)
def test_unsupported_numpy_operand_raises_type_error(op, other):
    _, a = counting((3,))
    for f in [a, flint(1)]:
        with pytest.raises(TypeError):
            op(f, other)
        with pytest.raises(TypeError):
            op(other, f)


# ---- Comparison ----


@pytest.mark.parametrize("op", COMPARISONS)
def test_comparison_matches_the_scalar(op):
    a = edges()
    for shift in range(11):
        b = edges(shift)
        expected = [op(f, g) for f, g in zip(flints(a), flints(b))]
        assert_same_bools(op(a, b), np.array(expected).reshape(a.shape))
        g = b[0, 0]
        expected = [op(f, g) for f in flints(a)]
        assert_same_bools(op(a, g), np.array(expected).reshape(a.shape))
        expected = [op(g, f) for f in flints(a)]
        assert_same_bools(op(g, a), np.array(expected).reshape(a.shape))


def test_comparison_of_empty_and_zero_dimensional():
    for shape in [(0,), (2, 0), ()]:
        _, a = counting(shape)
        assert_same_bools(a == a, np.ones(shape, dtype=bool))


def test_comparison_result_is_an_ordinary_array():
    _, a = counting((3,))
    result = a == a
    result[0] = False
    assert result.tolist() == [False, True, True]


def test_comparison_with_other_types():
    _, a = counting((3,))
    assert (a == "1") is False and (a != "1") is True
    with pytest.raises(TypeError):
        a < "1"
