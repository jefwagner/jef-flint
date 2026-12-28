"""Indexing with masks, integer arrays, lists and None, which follows numpy."""

import collections
import math
import random
import threading
import warnings

import numpy as np
import pytest

from jef_flint import flint, flint_array

INF, NAN = math.inf, math.nan

# Older versions of numpy only warn about a wrong index if nothing is selected.
pytestmark = pytest.mark.filterwarnings("ignore:Out of bound index found:DeprecationWarning")


def counting(shape):
    """An array in which every bound is different, and its bounds."""
    lb = np.arange(math.prod(shape), dtype="f8").reshape(shape)
    ub = np.asarray(lb + 0.5)
    return flint_array.from_bounds(lb, ub), lb, ub


def assert_holds(a, lb, ub):
    assert np.array_equal(a.lb, lb) and np.array_equal(a.ub, ub)


def random_shape(rng):
    while True:
        shape = tuple(rng.choices([0, 1, 2, 3, 4], [1, 3, 6, 6, 4], k=rng.randint(0, 8)))
        if math.prod(max(n, 1) for n in shape) <= 600:
            return shape


class RandomKey:
    """A random key for an array of this shape, sometimes a wrong one."""

    def __init__(self, shape, rng):
        self.rng, self.kinds = rng, set()
        base = rng.choice([(), (1,), (2,), (3,), (2, 3), (0,)])
        # few arrays for a mask, whose length depends on what is in it
        self.has_mask = rng.random() < 0.35
        items, axis = [], 0
        while axis < len(shape):
            kind = rng.choice(["int", "slice", "slice", "array", "array", "list", "mask", "stop"])
            if kind == "stop":
                break
            if kind == "mask" and self.has_mask:
                ndim = min(rng.choice([1, 1, 2, 3]), len(shape) - axis)
                items.append(self.mask(shape[axis : axis + ndim]))
                self.has_mask = False
                axis += ndim
                continue
            items.append(self.item(kind, shape[axis], base))
            axis += 1
        for extra, chance in ((None, 0.15), (None, 0.05), (Ellipsis, 0.2)):
            if rng.random() < chance:
                items.insert(rng.randint(0, len(items)), extra)
                self.kinds.add(repr(extra))
        self.key = items[0] if len(items) == 1 and rng.random() < 0.8 else tuple(items)

    def index(self, dim):
        wrong = self.rng.random() < 0.004 or dim == 0
        return self.rng.randint(-dim - wrong, dim - 1 + wrong)

    def item(self, kind, dim, base):
        self.kinds.add(kind if kind != "mask" else "int")
        rng = self.rng
        if kind in ("int", "mask"):
            return rng.choice([int, np.int64, np.array])(self.index(dim))
        if kind == "slice":
            if rng.random() < 0.4:
                return slice(None)
            ends = [None, *range(-dim - 1, dim + 2)]
            return slice(rng.choice(ends), rng.choice(ends), rng.choice([None, 1, 2, -1, -2]))
        shape = base if rng.random() < 0.7 else tuple(1 for _ in base)
        if rng.random() < 0.02:
            shape = (4,)
        values = [self.index(dim) for _ in range(math.prod(shape))]
        array = np.array(values, dtype=rng.choice(["i8", "i4", ">i2", "i8"])).reshape(shape)
        if kind == "list" and array.ndim:
            return array.tolist() if array.ndim > 1 or rng.random() < 0.7 else tuple(array.tolist())
        return array[..., ::-1][..., ::-1] if array.ndim else array

    def mask(self, dims):
        self.kinds.add(f"mask of {len(dims)}")
        rng = self.rng
        if rng.random() < 0.03:
            dims = (*dims[:-1], dims[-1] + 1)
        mask = np.array([rng.random() < 0.5 for _ in range(math.prod(dims))], bool).reshape(dims)
        return mask.tolist() if rng.random() < 0.3 and mask.size else mask


def random_keys(count, seed):
    """Shapes and keys that need numpy. A tuple alone would be the whole key, not a list."""
    rng = random.Random(seed)
    while count:
        shape = random_shape(rng)
        made = RandomKey(shape, rng)
        key = made.key
        if made.kinds - {"int", "slice", "Ellipsis"}:
            count -= 1
            yield shape, key, made.kinds, rng


def test_reading_follows_numpy():
    counts = collections.Counter()
    for shape, key, kinds, _ in random_keys(6000, seed=1):
        a, lb, ub = counting(shape)
        try:
            expected = lb[key]
        except (IndexError, ValueError) as error:
            with pytest.raises(type(error)):
                a[key]
            counts["wrong"] += 1
            continue
        if np.ndim(expected) > 8:
            with pytest.raises(ValueError, match="8 dimensions"):
                a[key]
            counts["too many axes"] += 1
            continue
        result = a[key]
        assert type(result) is (flint if isinstance(expected, np.generic) else flint_array)
        assert np.shape(result.lb) == np.shape(expected), (shape, key)
        assert np.array_equal(result.lb, expected) and np.array_equal(result.ub, ub[key])
        assert_holds(a, lb, ub)
        counts.update(kinds)
        counts["empty"] += np.size(expected) == 0
        counts["scalar"] += type(result) is flint
        counts["elements"] += np.size(expected)
    least = {"array": 500, "list": 500, "mask of 1": 150, "mask of 2": 50, "mask of 3": 20}
    least |= {"None": 300, "Ellipsis": 300, "int": 500, "slice": 500, "wrong": 200}
    least |= {"empty": 300, "scalar": 20, "too many axes": 5, "elements": 20_000}
    assert all(counts[kind] >= n for kind, n in least.items()), counts


def random_value(shape, rng):
    """A value that can be broadcast to the shape, or sometimes not, and its bounds."""
    if rng.random() < 0.2:
        return flint_array.from_bounds(np.array([-2.0]), np.array([-1.0]))[0], -2.0, -1.0
    shape = [1 if rng.random() < 0.2 else n for n in shape]
    shape = shape[rng.randint(0, len(shape)) :] if rng.random() < 0.3 else shape
    if len(shape) < 8 and rng.random() < 0.1:
        shape = [1, *shape]
    if shape and rng.random() < 0.05:
        shape[rng.randrange(len(shape))] += 1
    a, lb, ub = counting(shape)
    lb, ub = np.asarray(-1.0 - lb), np.asarray(-0.5 - lb)
    return flint_array.from_bounds(lb, ub), lb, ub


def test_assignment_follows_numpy():
    counts = collections.Counter()
    for shape, key, _, rng in random_keys(6000, seed=2):
        a, lb, ub = counting(shape)
        try:
            selected = np.zeros(shape)[key]
        except (IndexError, ValueError) as error:
            with pytest.raises(type(error)):
                a[key] = 1
            assert_holds(a, lb, ub)
            counts["wrong key"] += 1
            continue
        if selected.ndim > 8:
            with pytest.raises(ValueError, match="8 dimensions"):
                a[key] = 1
            continue
        value, value_lb, value_ub = random_value(selected.shape, rng)
        extra = np.ndim(value_lb) - selected.ndim
        longer = extra > 0 and max(np.shape(value_lb)[:extra]) > 1
        if extra > 0:
            # numpy refuses these for a mask, and its versions differ for one element
            value_lb, value_ub = value_lb[(0,) * extra], value_ub[(0,) * extra]
        if longer or (isinstance(selected, np.generic) and extra > 0):
            fits = False
        else:
            new_lb, new_ub = lb.copy(), ub.copy()
            try:
                new_lb[key], new_ub[key] = value_lb, value_ub
                fits = True
            except ValueError:
                fits = False
        snapshot = a.lb
        if fits:
            a[key] = value
            assert_holds(a, new_lb, new_ub)
            counts["fits"] += 1
            counts["changed"] += not np.array_equal(new_lb, lb)
        else:
            with pytest.raises(ValueError, match="can't assign an array of shape"):
                a[key] = value
            assert_holds(a, lb, ub)
            counts["does not fit"] += 1
        assert np.array_equal(snapshot, lb)
    least = {"fits": 3000, "changed": 2000, "does not fit": 100, "wrong key": 200}
    assert all(counts[kind] >= n for kind, n in least.items()), counts


@pytest.mark.parametrize(
    "key, message",
    [
        (True, "a single bool"),
        (np.False_, "a single bool"),
        (np.array(True), "a single bool"),
        (counting((3,))[0], "use a comparison"),
        (flint(1), "not 'flint'"),
        (np.ma.array([0, 1], mask=[True, False]), "mask would be lost"),
        (np.array([1.0]), "integer"),
        (np.array(1.0), "integer"),
        (np.array(["a"]), "integer"),
        (np.array([None]), "integer"),
        (np.array([], dtype="f8"), "integer"),
        ([1.0], None),
        (["a"], None),
        ([flint(1)], None),
        ([None], None),
        ([10**30], None),
        ("a", "not 'str'"),
        (1.0, "not 'float'"),
        ({0}, "not 'set'"),
        ([4], "out of bounds"),
        ([-5], "out of bounds"),
        (np.array([2**63], dtype="u8"), "out of bounds"),
        ([True, False], "bool"),
        (np.ones((3, 3), bool), "bool"),
        (np.ones((2, 5), bool), "bool"),
    ],
    ids=lambda x: repr(x).replace("\n", ""),
)
def test_refused_keys(key, message):
    a, lb, ub = counting((3, 4))
    for whole in (key, (key, [0]), ([0], key), (None, key), (key, None), (..., key, None)):
        # numpy looks at the array first if it comes first, unless there are too many axes
        in_front = whole is key or (whole[0] is key and np.ndim(key) < 2)
        for action in (lambda: a[whole], lambda: a.__setitem__(whole, 1)):
            with pytest.raises(IndexError, match=message if in_front else None):
                action()
    assert_holds(a, lb, ub)


def test_other_refused_keys():
    a, lb, ub = counting((3, 4))
    whole = np.ones((3, 4), bool)
    for key in ((whole, slice(None)), (slice(None), whole), (whole, 0)):
        for action in (lambda: a[key], lambda: a.__setitem__(key, 1)):
            with pytest.raises(IndexError, match="too many indices"):
                action()
    for key in (([0], [0], [0]), ([0, 1], [0, 1, 2]), (..., [0], ...), (None, 7), ([0], 10**30)):
        for action in (lambda: a[key], lambda: a.__setitem__(key, 1)):
            with pytest.raises(IndexError):
                action()
    for key in ([[0, 1], [2]], ([0], [[0, 1], [2]])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # numpy 1.23 warns before it is refused
            with pytest.raises((IndexError, ValueError)):
                a[key]
    with pytest.raises(ValueError):
        a[::0, [0]]
    with pytest.raises(ValueError, match="8 dimensions"):
        a[(None,) * 7]
    assert_holds(a, lb, ub)


def test_refused_values_change_nothing():
    a, lb, ub = counting((3, 4))
    for key in ([0, 1], a > 3, ([0, 1], [0, 1]), (None, 1), np.array([True, False, True])):
        for value in ([1, "2"], "1", None, np.array([True])):
            with pytest.raises(TypeError):
                a[key] = value
        with pytest.raises(ValueError, match="can't assign an array of shape"):
            a[key] = np.zeros(7)
        with pytest.raises(OverflowError):
            a[key] = 10**400
    with pytest.raises(ValueError, match="can't assign"):
        a[np.array(0), 0] = np.zeros(1)  # one element takes no array with axes
    assert_holds(a, lb, ub)


def test_repeated_places():
    a, _, _ = counting((3,))
    a[[0, 0, 1, 0]] = np.array([5, 6, 7, 8])
    assert a.lb.tolist() == [8, 7, 2]
    a[[1, 1]] += 1
    assert a[1] == 8 and a[1] != 9
    a, _, _ = counting((2, 2))
    a[[0, 0], [1, 1]] = np.array([5, 6])
    assert a.lb.tolist() == [[0, 6], [2, 3]]


def test_assigning_an_array_to_a_part_of_itself():
    a, lb, ub = counting((4, 3))
    a[[3, 2, 1, 0]] = a
    assert_holds(a, lb[::-1], ub[::-1])
    a[:, [2, 1, 0]] = a
    assert_holds(a, lb[::-1, ::-1], ub[::-1, ::-1])
    a[a > 5] = a[a > 5][0]
    assert (a.lb[:2] == 11).all() and (a.lb[2:] <= 5).all()


def test_exports_keep_their_values():
    for key in ([0, 2], np.array([True, False, True]), ([0, 2],), (None, 1)):
        a, lb, _ = counting((3,))
        before = a.lb
        a[key] = -1
        assert np.array_equal(before, lb) and not np.array_equal(a.lb, lb)
        assert not before.flags.writeable


def test_results_are_copies():
    a, lb, ub = counting((3, 4))
    for key in ([0, 1], a >= 0, None, (slice(None), None), ([0, 1], [0, 1]), (slice(None), [0])):
        part = a[key]
        part[...] = -1
        assert_holds(a, lb, ub)


def test_lists_ranges_and_nested_tuples():
    a, lb, ub = counting((3, 4))
    assert_holds(a[range(1, 3)], lb[1:], ub[1:])
    assert_holds(a[(0, 2),], lb[[0, 2]], ub[[0, 2]])
    assert_holds(a[range(2), (1, 3)], lb[[0, 1], [1, 3]], ub[[0, 1], [1, 3]])
    assert a[[]].shape == (0, 4) and a[:, []].shape == (3, 0) and a[[[]]].shape == (1, 0, 4)
    assert a[[True, False, True]].shape == (2, 4)
    assert type(a[np.array(1), 2]) is flint and a[np.array(1)].shape == (4,)


def test_objects_with_an_index_are_asked_once():
    a, lb, ub = counting((3, 4))
    calls = []

    class Index:
        def __index__(self):
            calls.append(1)
            return len(calls)

    assert_holds(a[Index(), [0, 1]], lb[1, :2], ub[1, :2])
    assert_holds(a[[0, 1], Index() : 4], lb[:2, 2:], ub[:2, 2:])
    assert len(calls) == 2


def test_a_comparison_splits_an_array_into_three_parts():
    inside = [(-1, 1), (0, 0), (-2, 0), (0, 3), (-INF, INF), (-INF, 0)]
    below = [(-3, -1), (-INF, -5e-324)]
    above = [(5e-324, 1), (np.finfo("f8").max, INF)]
    every = np.array(inside + below + above + [(NAN, NAN)], dtype="f8")
    a = flint_array.from_bounds(every[:, 0], every[:, 1])
    for zero in (0, flint(0)):
        parts = [a[a < zero], a[a == zero], a[a > zero]]
        assert [part.size for part in parts] == [len(below), len(inside), len(above)]
        assert parts[0].ub.tolist() == [ub for _, ub in below]
        # NaN is in none of them, and only the opposite of a comparison takes it
        assert a[a <= zero].size == len(below) + len(inside)
        assert a[~(a > zero)].size == len(below) + len(inside) + 1
    rng = np.random.default_rng(1)
    ends = np.sort(rng.integers(-4, 5, (200, 2)).astype("f8"))
    a = flint_array.from_bounds(ends[:, 0], ends[:, 1])
    for x in (0, 1.5, a[0], flint(1) / 0):
        assert ((a < x).astype(int) + (a == x) + (a > x) == 1).all()


def test_result_too_large_for_memory():
    n = 2**22
    wide, long = np.zeros((1, n), dtype=int), np.zeros((n, 1), dtype=int)
    a, lb, ub = counting((3,))
    row = flint_array.from_numpy(np.ones((1, n)))
    for action in (
        lambda: counting((3, 3))[0][wide, long],
        lambda: counting((3, 3))[0].__setitem__((wide, long), 1),
        lambda: row[np.zeros(n, dtype=int)],
    ):
        with pytest.raises(MemoryError):
            action()


def test_threads_that_change_the_index():
    # large enough for numpy to let other threads run while it uses the index
    n = 20_000
    a, _, _ = counting((n,))
    forwards, backwards = np.arange(n), np.arange(n)[::-1].copy()
    places = forwards.copy()
    stop = threading.Event()

    def change():
        while not stop.is_set():
            places[:] = backwards
            places[:] = forwards

    thread = threading.Thread(target=change)
    thread.start()
    try:
        for _ in range(300):
            for key in (places, (places, None)):
                part = a[key]
                assert np.array_equal(part.ub, part.lb + 0.5)
    finally:
        stop.set()
        thread.join()
