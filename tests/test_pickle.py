"""Pickling and copying, which keep every bound bit for bit, and `flint.from_bounds`."""

import copy
import io
import itertools
import math
import multiprocessing
import pickle
import random
import struct
import threading
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest

import jef_flint
from jef_flint import flint, flint_array

INF, NAN = math.inf, math.nan
MAX, TINY = float(np.finfo("f8").max), 5e-324
PROTOCOLS = range(pickle.HIGHEST_PROTOCOL + 1)

# Bounds that are easy to lose.
SPECIAL = [
    (0.1, 0.1),
    (-0.0, 0.0),
    (0.0, -0.0),
    (-INF, INF),
    (MAX, INF),
    (-INF, -MAX),
    (-TINY, TINY),
    (1.0, math.nextafter(1.0, 2.0)),
    (NAN, NAN),
]


def bits(x):
    """The type, the shape and the bits of the bounds."""
    lb, ub = np.asarray(x.lb), np.asarray(x.ub)
    return type(x), lb.shape, lb.tobytes(), ub.tobytes()


def random_array(rng, shape):
    lb = np.array([rng.uniform(-1, 1) * 2.0 ** rng.randint(-99, 99) for _ in range(math.prod(shape))])
    ub = lb + np.abs(lb) * rng.random()
    for i in range(0, lb.size, 3):
        lb[i], ub[i] = rng.choice(SPECIAL)
    return flint_array.from_bounds(lb.reshape(shape), ub.reshape(shape))


# ---- Pickling ----


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_flints(protocol):
    for lb, ub in SPECIAL:
        x = flint.from_bounds(lb, ub)
        loaded = pickle.loads(pickle.dumps(x, protocol))
        if math.isnan(lb):
            assert type(loaded) is flint and math.isnan(loaded.lb) and math.isnan(loaded.ub)
        else:
            assert bits(loaded) == bits(x)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_arrays_of_random_shapes(protocol):
    rng = random.Random(protocol)
    for turn in range(200):
        shape = tuple(rng.choice([0, 1, 1, 2, 2, 3, 4]) for _ in range(turn % 9))
        a = random_array(rng, shape)
        loaded = pickle.loads(pickle.dumps(a, protocol))
        assert bits(loaded) == bits(a) and loaded.shape == shape
        if loaded.size:
            before = bits(a)
            loaded[...] = 1  # it can be written to, and is independent
            assert bits(a) == before


@dataclass
class Result:
    name: str
    value: flint
    values: flint_array


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_containers(protocol):
    a, x = flint_array.from_list([1, 0.1]), flint(0.1)
    result = Result("a", x, a)
    loaded = pickle.loads(pickle.dumps({"list": [a, x, a], "result": result}, protocol))
    first, second, third = loaded["list"]
    assert first is third and first is loaded["result"].values
    assert bits(first) == bits(a) and bits(second) == bits(x)
    assert loaded["result"].name == "a" and bits(loaded["result"].value) == bits(x)


def test_buffers_out_of_band():
    a = random_array(random.Random(1), (100, 100))
    buffers = []
    data = pickle.dumps(a, 5, buffer_callback=buffers.append)
    assert len(buffers) == 2 and len(data) < 200
    assert [bytes(buffer.raw()) for buffer in buffers] == [a.lb.tobytes(), a.ub.tobytes()]
    assert bits(pickle.loads(data, buffers=buffers)) == bits(a)
    before = bits(a)
    for kind in (bytes, bytearray, memoryview, np.frombuffer):
        copies = [kind(buffer.raw()) for buffer in buffers]
        assert bits(pickle.loads(data, buffers=copies)) == before
    # the array doesn't keep the buffers that it was loaded from
    writable = [bytearray(buffer.raw()) for buffer in buffers]
    loaded = pickle.loads(data, buffers=writable)
    for buffer in writable:
        buffer[:] = bytes(len(buffer))
    assert bits(loaded) == before
    # and the buffers are a snapshot
    a[0] = 1
    assert bits(pickle.loads(data, buffers=buffers)) == before


def in_another_process(x):
    return x, x + 1


def test_another_process():
    a, x = random_array(random.Random(2), (3, 4)), flint(0.1)
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        for sent, (same, more) in zip((a, x), pool.map(in_another_process, (a, x))):
            assert bits(same) == bits(sent) and bits(more) == bits(sent + 1)


# Pickles of `STORED_FLINT` and `STORED_ARRAY`, made on 2026-12-27, one for each protocol.
# They must load for ever once a version is released: don't replace them, add to them.
STORED_FLINT = flint.from_bounds(-0.0, 0.1)
STORED_ARRAY = flint_array.from_bounds(
    np.array([[0.1, -INF, -0.0]]), np.array([[0.25, INF, TINY]])
)
STORED = [
    (
        (
            b'cjef_flint\n_flint_from_p'
            b'ickle\np0\n(F-0.0\nF0.1\ntp1'
            b'\nRp2\n.'
        ),
        (
            b'cjef_flint\n_array_from_p'
            b'ickle\np0\n(I1\n(I1\nI3\ntp1\n'
            b'c_codecs\nencode\np2\n(V\x9a\x99\x99'
            b'\x99\x99\x99\xb9?\\u0000\\u0000\\u0000\\'
            b'u0000\\u0000\\u0000\xf0\xff\\u000'
            b'0\\u0000\\u0000\\u0000\\u000'
            b'0\\u0000\\u0000\x80\np3\nVlatin'
            b'1\np4\ntp5\nRp6\ng2\n(V\\u0000'
            b'\\u0000\\u0000\\u0000\\u0000'
            b'\\u0000\xd0?\\u0000\\u0000\\u00'
            b'00\\u0000\\u0000\\u0000\xf0\x7f\x01\\'
            b'u0000\\u0000\\u0000\\u0000\\'
            b'u0000\\u0000\\u0000\np7\ng4\n'
            b'tp8\nRp9\ntp10\nRp11\n.'
        ),
    ),
    (
        (
            b'cjef_flint\n_flint_from_p'
            b'ickle\nq\x00(G\x80\x00\x00\x00\x00\x00\x00\x00G?\xb9\x99\x99\x99'
            b'\x99\x99\x9atq\x01Rq\x02.'
        ),
        (
            b'cjef_flint\n_array_from_p'
            b'ickle\nq\x00(K\x01(K\x01K\x03tq\x01c_cod'
            b'ecs\nencode\nq\x02(X"\x00\x00\x00\xc2\x9a\xc2\x99\xc2'
            b'\x99\xc2\x99\xc2\x99\xc2\x99\xc2\xb9?\x00\x00\x00\x00\x00\x00\xc3\xb0\xc3\xbf\x00\x00\x00\x00'
            b'\x00\x00\x00\xc2\x80q\x03X\x06\x00\x00\x00latin1q\x04tq\x05R'
            b'q\x06h\x02(X\x1a\x00\x00\x00\x00\x00\x00\x00\x00\x00\xc3\x90?\x00\x00\x00\x00\x00'
            b'\x00\xc3\xb0\x7f\x01\x00\x00\x00\x00\x00\x00\x00q\x07h\x04tq\x08Rq\ttq'
            b'\nRq\x0b.'
        ),
    ),
    (
        (
            b'\x80\x02cjef_flint\n_flint_from'
            b'_pickle\nq\x00G\x80\x00\x00\x00\x00\x00\x00\x00G?\xb9\x99\x99'
            b'\x99\x99\x99\x9a\x86q\x01Rq\x02.'
        ),
        (
            b'\x80\x02cjef_flint\n_array_from'
            b'_pickle\nq\x00(K\x01K\x01K\x03\x86q\x01c_co'
            b'decs\nencode\nq\x02X"\x00\x00\x00\xc2\x9a\xc2\x99\xc2'
            b'\x99\xc2\x99\xc2\x99\xc2\x99\xc2\xb9?\x00\x00\x00\x00\x00\x00\xc3\xb0\xc3\xbf\x00\x00\x00\x00'
            b'\x00\x00\x00\xc2\x80q\x03X\x06\x00\x00\x00latin1q\x04\x86q\x05R'
            b'q\x06h\x02X\x1a\x00\x00\x00\x00\x00\x00\x00\x00\x00\xc3\x90?\x00\x00\x00\x00\x00\x00'
            b'\xc3\xb0\x7f\x01\x00\x00\x00\x00\x00\x00\x00q\x07h\x04\x86q\x08Rq\ttq\n'
            b'Rq\x0b.'
        ),
    ),
    (
        (
            b'\x80\x03cjef_flint\n_flint_from'
            b'_pickle\nq\x00G\x80\x00\x00\x00\x00\x00\x00\x00G?\xb9\x99\x99'
            b'\x99\x99\x99\x9a\x86q\x01Rq\x02.'
        ),
        (
            b'\x80\x03cjef_flint\n_array_from'
            b'_pickle\nq\x00(K\x01K\x01K\x03\x86q\x01C\x18\x9a\x99'
            b'\x99\x99\x99\x99\xb9?\x00\x00\x00\x00\x00\x00\xf0\xff\x00\x00\x00\x00\x00\x00\x00\x80q\x02'
            b'C\x18\x00\x00\x00\x00\x00\x00\xd0?\x00\x00\x00\x00\x00\x00\xf0\x7f\x01\x00\x00\x00\x00\x00'
            b'\x00\x00q\x03tq\x04Rq\x05.'
        ),
    ),
    (
        (
            b'\x80\x04\x95:\x00\x00\x00\x00\x00\x00\x00\x8c\tjef_flint\x94\x8c'
            b'\x12_flint_from_pickle\x94\x93\x94G\x80'
            b'\x00\x00\x00\x00\x00\x00\x00G?\xb9\x99\x99\x99\x99\x99\x9a\x86\x94R\x94.'
        ),
        (
            b'\x80\x04\x95g\x00\x00\x00\x00\x00\x00\x00\x8c\tjef_flint\x94\x8c'
            b'\x12_array_from_pickle\x94\x93\x94(K'
            b'\x01K\x01K\x03\x86\x94C\x18\x9a\x99\x99\x99\x99\x99\xb9?\x00\x00\x00\x00\x00\x00\xf0'
            b'\xff\x00\x00\x00\x00\x00\x00\x00\x80\x94C\x18\x00\x00\x00\x00\x00\x00\xd0?\x00\x00\x00\x00'
            b'\x00\x00\xf0\x7f\x01\x00\x00\x00\x00\x00\x00\x00\x94t\x94R\x94.'
        ),
    ),
    (
        (
            b'\x80\x05\x95:\x00\x00\x00\x00\x00\x00\x00\x8c\tjef_flint\x94\x8c'
            b'\x12_flint_from_pickle\x94\x93\x94G\x80'
            b'\x00\x00\x00\x00\x00\x00\x00G?\xb9\x99\x99\x99\x99\x99\x9a\x86\x94R\x94.'
        ),
        (
            b'\x80\x05\x95g\x00\x00\x00\x00\x00\x00\x00\x8c\tjef_flint\x94\x8c'
            b'\x12_array_from_pickle\x94\x93\x94(K'
            b'\x01K\x01K\x03\x86\x94C\x18\x9a\x99\x99\x99\x99\x99\xb9?\x00\x00\x00\x00\x00\x00\xf0'
            b'\xff\x00\x00\x00\x00\x00\x00\x00\x80\x94C\x18\x00\x00\x00\x00\x00\x00\xd0?\x00\x00\x00\x00'
            b'\x00\x00\xf0\x7f\x01\x00\x00\x00\x00\x00\x00\x00\x94t\x94R\x94.'
        ),
    ),
]


@pytest.mark.parametrize("protocol", range(6))
def test_stored_pickles(protocol):
    one, array = STORED[protocol]
    assert bits(pickle.loads(one)) == bits(STORED_FLINT)
    assert bits(pickle.loads(array)) == bits(STORED_ARRAY)
    if protocol >= 2:
        new = [pickle.dumps(x, protocol) for x in (STORED_FLINT, STORED_ARRAY)]
        for data in (one, array, *new):
            assert b"numpy" not in data and b"_jef_flint" not in data
            assert b"jef_flint" in data


# ---- Damaged pickles ----


def load(*arguments):
    return jef_flint._array_from_pickle(*arguments)


def packed(*values):
    return struct.pack(f"<{len(values)}d", *values)


ONE, TWO = packed(1.0), packed(1.0, 2.0)


@pytest.mark.parametrize(
    "arguments, error, message",
    [
        ((2, (1,), ONE, ONE), ValueError, "format 2"),
        ((2, "something", "else"), ValueError, "format 2"),
        ((10**30,), ValueError, f"format {10**30}"),
        ((-1, (1,), ONE, ONE), ValueError, "format -1"),
        (("1", (1,), ONE, ONE), TypeError, None),
        ((1.0, (1,), ONE, ONE), TypeError, None),
        ((1, (1,), ONE), TypeError, "a shape and two bounds"),
        ((1, (1,), ONE, ONE, ONE), TypeError, "a shape and two bounds"),
        ((1,), TypeError, "a shape and two bounds"),
        ((1, [1], ONE, ONE), TypeError, "tuple of integers"),
        ((1, 1, ONE, ONE), TypeError, "tuple of integers"),
        ((1, (1.0,), ONE, ONE), TypeError, "tuple of integers"),
        ((1, (-1,), ONE, ONE), ValueError, "not possible"),
        ((1, (10**30,), ONE, ONE), ValueError, "not possible"),
        ((1, (2**62, 2**62), ONE, ONE), ValueError, "too big"),
        ((1, (0, 2**63), b"", b""), ValueError, "too big"),
        ((1, (1,) * 9, ONE, ONE), ValueError, "too many dimensions"),
        ((1, (1,) * 10**6, ONE, ONE), ValueError, "too many dimensions"),
        ((1, (2**62,), ONE, ONE), ValueError, "don't fit the shape"),
        ((1, (2,), ONE, TWO), ValueError, "8 bytes of pickled bounds don't fit the shape"),
        ((1, (2,), TWO, ONE), ValueError, "8 bytes"),
        ((1, (1,), TWO, ONE), ValueError, "16 bytes"),
        ((1, (1,), ONE, ONE[:7]), ValueError, "7 bytes"),
        ((1, (1,), ONE, ONE + b"x"), ValueError, "9 bytes"),
        ((1, (0,), b"", ONE), ValueError, "8 bytes"),
        ((1, (), b"", b""), ValueError, "0 bytes"),
        ((1, (1,), packed(2.0), ONE), ValueError, "not every pair of bounds"),
        ((1, (1,), packed(NAN), ONE), ValueError, "not every pair of bounds"),
        ((1, (1,), packed(INF), packed(INF)), ValueError, "not every pair of bounds"),
        ((1, (1,), "12345678", ONE), TypeError, None),
        ((1, (1,), ONE, None), TypeError, None),
        ((1, (1,), ONE, 1.0), TypeError, None),
        ((1, (1,), memoryview(TWO)[::2], ONE), ValueError, "not contiguous"),
    ],
    ids=lambda x: repr(x)[:40],
)
def test_damaged_arrays(arguments, error, message):
    with pytest.raises(error, match=message):
        load(*arguments)


@pytest.mark.parametrize(
    "bounds, error",
    [
        ((2.0, 1.0), ValueError),
        ((NAN, 1.0), ValueError),
        ((INF, INF), ValueError),
        (("1", 1.0), TypeError),
        ((1.0,), TypeError),
        ((1.0, 1.0, 1.0), TypeError),
    ],
)
def test_damaged_flints(bounds, error):
    with pytest.raises(error):
        jef_flint._flint_from_pickle(*bounds)


def test_random_damage():
    """Wrong bytes give valid intervals or an error, but never a broken array."""
    rng = random.Random(3)
    good = bad = 0
    for _ in range(3000):
        a = random_array(rng, (rng.randint(1, 3),))
        bounds = [bytearray(a.lb.tobytes()), bytearray(a.ub.tobytes())]
        for _ in range(rng.randint(1, 3)):
            damaged = rng.choice(bounds)
            damaged[rng.randrange(len(damaged))] = rng.randrange(256)
        try:
            loaded = load(1, a.shape, *bounds)
        except ValueError:
            bad += 1
            continue
        good += 1
        assert [loaded.lb.tobytes(), loaded.ub.tobytes()] == bounds
        for lb, ub in zip(loaded.lb, loaded.ub):
            both_nan = math.isnan(lb) and math.isnan(ub)
            assert both_nan or (lb <= ub and lb != INF and ub != -INF)
    assert good > 200 and bad > 200


def test_other_damage_is_an_exception():
    """Cut off or changed anywhere, a pickle never does worse than an exception."""
    data = pickle.dumps(random_array(random.Random(4), (2, 2)), 5)

    class OnlyOurs(pickle.Unpickler):
        def find_class(self, module, name):  # damage must not call anything else
            assert (module, name) == ("jef_flint", "_array_from_pickle")
            return super().find_class(module, name)

    for i in range(len(data)):
        changed = bytearray(data)
        changed[i] ^= 1
        for damaged in (data[:i], bytes(changed)):
            try:
                OnlyOurs(io.BytesIO(damaged)).load()
            except Exception:  # noqa: S110 (pickle raises many kinds)
                pass


# ---- Copying ----


def test_a_copy_of_a_flint_is_the_flint():
    x = flint(0.1)
    assert copy.copy(x) is x and copy.deepcopy(x) is x
    assert copy.deepcopy([x, x])[1] is x
    assert not hasattr(x, "copy")


WRITES = [
    (0, 1),
    ((0, 1), flint(0.5)),
    (slice(None), 7),
    (..., 7),
    (np.array([True, False]), 3),
    ([1, 0], 5),
    (([0, 1], [1, 1]), 5),
    ((None, 1), 5),
]


@pytest.mark.parametrize("make", [flint_array.copy, copy.copy, copy.deepcopy])
def test_copies_of_arrays_are_independent(make):
    for (key, value), writes_to_copy in itertools.product(WRITES, (True, False)):
        a = random_array(random.Random(5), (2, 3))
        before, exported = bits(a), a.lb
        b = make(a)
        assert type(b) is flint_array and b is not a and bits(b) == before
        written, other = (b, a) if writes_to_copy else (a, b)
        written[key] = value
        assert bits(other) == before != bits(written)
        assert exported.tobytes() == before[2]


def test_deepcopy_of_containers():
    a = flint_array.from_list([1, 2])
    first, second, inner = copy.deepcopy([a, a, {"a": a}])
    assert first is second is inner["a"] and first is not a
    shallow = copy.copy([a])
    assert shallow[0] is a


def test_copy_takes_no_arguments():
    with pytest.raises(TypeError):
        flint_array.from_list([1]).copy("C")


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (1,) * 8])
def test_copies_of_unusual_shapes(shape):
    a = random_array(random.Random(6), shape)
    assert bits(a.copy()) == bits(copy.deepcopy(a)) == bits(a)


def test_threads_never_see_half_a_write():
    a = flint_array.from_bounds(np.zeros(1000), np.zeros(1000))
    stop, errors = threading.Event(), []

    def write():
        for i in itertools.count():
            if stop.is_set():
                break
            a[...] = i % 100

    def read(make):
        try:
            for _ in range(80):
                b = make(a)
                assert np.array_equal(b.lb, b.ub) and (b.lb == b.lb[0]).all()
        except BaseException as error:
            errors.append(error)

    makers = [
        flint_array.copy,
        copy.deepcopy,
        lambda a: pickle.loads(pickle.dumps(a, 4)),
        lambda a: pickle.loads(pickle.dumps(a, 5)),
    ]
    writer = threading.Thread(target=write)
    readers = [threading.Thread(target=read, args=(make,)) for make in makers]
    for thread in (writer, *readers):
        thread.start()
    for thread in readers:
        thread.join()
    stop.set()
    writer.join()
    assert not errors


# ---- flint.from_bounds ----


def test_from_bounds_keeps_the_bits():
    for lb, ub in SPECIAL:
        x = flint.from_bounds(lb, ub)
        assert struct.pack("2d", x.lb, x.ub) == struct.pack("2d", lb, ub)
    assert type(flint.from_bounds(1, 2)) is flint


@pytest.mark.parametrize(
    "value",
    [1, -3, 2**53, 2**53 + 2, 2**1000, -(2**70), 0.1]
    + [np.float64(0.1), np.float32(0.1), np.int8(-3), np.int64(2**53), np.uint64(2**63)],
    ids=repr,
)
def test_from_bounds_accepts(value):
    x = flint.from_bounds(value, value)
    exact = Fraction(value.item() if isinstance(value, np.generic) else value)
    assert type(x.lb) is float and Fraction(x.lb) == Fraction(x.ub) == exact


@pytest.mark.parametrize(
    "value, error, message",
    [
        (2**53 + 1, ValueError, "exactly"),
        (-(2**60) - 1, ValueError, "exactly"),
        (10**400, ValueError, "exactly"),
        (np.int64(2**53 + 1), ValueError, "exactly"),
        (np.uint64(2**64 - 1), ValueError, "exactly"),
        ("1", TypeError, "not 'str'"),
        (None, TypeError, "not 'NoneType'"),
        (flint(1), TypeError, "not 'flint'"),
        (1j, TypeError, "not 'complex'"),
        (Fraction(1), TypeError, "not 'Fraction'"),
        (np.array(1.0), TypeError, "not 'ndarray'"),
        (np.longdouble(1), TypeError, "not supported"),
        (np.float16(1), TypeError, "not supported"),
        (np.bool_(True), TypeError, "not supported"),
    ],
    ids=repr,
)
def test_from_bounds_refuses(value, error, message):
    for bounds in ((value, INF), (-INF, value)):
        with pytest.raises(error, match=message):
            flint.from_bounds(*bounds)


@pytest.mark.parametrize(
    "bounds", [(2, 1), (NAN, 1), (1, NAN), (INF, INF), (-INF, -INF), (INF, -INF)]
)
def test_from_bounds_needs_an_interval(bounds):
    with pytest.raises(ValueError, match="not an interval"):
        flint.from_bounds(*bounds)
