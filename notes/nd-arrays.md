# N-dimensional arrays

The design agreed with jef on 2026-12-26 and the reasons for it: first the core
crate, then the Python class.

## In the core (`crates/jef-flint/src/nd/`)

`FlintNDArray<T, N>`, `FlintNDVec<T>`, `FlintNDView` and `FlintNDViewMut` are
`FlintArray`, `FlintVec`, `FlintView` and `FlintViewMut` with a shape.

- **The name says what the storage is,** as with the flat types: `Array` is
  inline and sized at compile time, `Vec` is on the heap. So a numpy array of
  any size is read into a `FlintNDVec`.
- **Concrete types, not one generic wrapper** `FlintND<S>`. They follow the
  existing family, and the wrapper doesn't compile with `FlintSoA<T>` as it
  is: its `T` is unconstrained (E0207).
- **The shape is a value,** also in `FlintNDArray`. Putting it in the type
  means computing `N` from it, which needs the incomplete
  `generic_const_exprs`.
- **Row-major,** like numpy's default and the 4×4 methods in `linalg.rs`.
- **Only views have strides.** Importing numbers copies anyway, because one
  float becomes two bounds, so numpy's strides never have to reach an owned
  type. Contiguous owned types export simply and go straight to the flat SIMD
  operators.
- **`FlintNDVec` can't grow,** because numpy may be looking at its memory.
- **Same shape or scalar only.** This is a subset of numpy's broadcasting, so
  the full rule can be added later without changing any result.
- **`from_bounds` rejects `[inf, inf]` and `[-inf, -inf]`:** infinity means
  "too big for a float", so such a pair contains no number. The operators
  never produce one.
- **`None` or panic:** constructors, reshape, `get` and slicing return `None`.
  Operators, comparisons and `assign` can't, so they panic if shapes differ.
  A binding must compare the shapes first.

Limits to know about:

- **`FlintNDArray` operators compile only for `N` from 1 to 64,** the vector
  sizes of `std::simd`. `FlintArray` has the same limit. The operators of its
  view work for any size.
- **Arithmetic on strided views copies them first.** Transposed
  multiplication took about 3.5 times as long as contiguous (100,000 elements,
  2026-12-26).
- **`from_flat`, `full`, `fill` and `from_values` on flints don't check the
  bounds.** They take what a `Flint` or flat array holds.

## In Python (`crates/jef-flint-py/`)

`jef_flint.flint_array` owns a `FlintNDVec<f64>`. What it does is in its
docstrings and in `tests/test_array.py`; these are the reasons.

- **`from_numpy` widens float32 by a float32 ULP,** because that is how
  precisely it was rounded. Converting it to float64 first would give an
  interval around `np.float32(0.1)` that misses 0.1.
- **`from_bounds` widens nothing,** so a round trip through numpy is exact.
- **Exports are snapshots.** `.lb` and `.ub` share the array's memory through
  an `Arc`, and every write goes through `Arc::make_mut`. The first write
  after an export copies the data if the export is still alive.
- **Slices copy,** so the class needs no strides and no shared parent.
  `a[:, 0] = x` still works, because Python makes it one call on `a`.
- **The data is behind a lock** that is never held while Python code can run.
  PyO3's own borrow check raised errors when an index object used the array,
  and would also when numpy releases the GIL during a conversion.
- **`__array_ufunc__ = None`** on both classes makes numpy leave its operators
  to us. Without it numpy loops over the elements and returns an array of
  Python objects.
- **`__array__` raises,** or numpy would take the array for a sequence.
- **Comparing with an unsupported numpy value raises `TypeError`,** also for
  `==`, while `flint(1) == "1"` is `False`.

Reaching numpy:

- **No numpy C API and no `numpy` crate:** only numpy's Python functions and
  the buffer protocol. So one abi3 wheel serves numpy 1 and 2.
- **PyO3 0.30 mixes up byte order.** On a little-endian machine its
  `PyBuffer` accepts `>d` as native, by its source, and refuses `<d`, which
  numpy 1.23 can produce. `elements` in `numpy.rs` therefore has numpy make
  the array native first.
- **PyO3's `PyBuffer` can't read 0-dimensional buffers** (`shape is null`), so
  arrays are flattened first.
- **Test against numpy 1.23.2 too:** the `<d` problem didn't show on numpy 2.

The elementary functions:

- **In the core they are methods of `FlintND`,** next to the comparisons, so owned
  arrays and strided views share them. They always give a `FlintNDVec`. A scalar as
  the first argument has its own method, such as `rpowf`.
- **`jef_flint.sin(x)` converts its argument,** as the operators already did. That
  hides nothing: the result is always a `flint` or `flint_array`.
- **The names are those of Python's `math`,** and there is no `jef_flint.pow` or
  `jef_flint.abs`: `from jef_flint import *` must not replace a builtin.
- **NaN outside the domain, no exception,** unlike `math.sqrt(-1)`. One bad element
  shouldn't cost the whole array.
- **A list converts each element as `flint()` does,** and doesn't go through a numpy
  array, which would turn the ints beside a float into floats and widen them.
- **Lists are for functions, not operators:** `a + [1, 2]` stays a `TypeError`.
- **Arrays in a list raise `TypeError`,** where numpy would stack them.
- **The methods are written out twice,** in `scalar.rs` and `array.rs`: PyO3 takes
  one block of methods for each class and doesn't expand macros inside it.

Speed, for a million float64 elements on 2026-12-26 (best of 7), as methods of an
array with values from 0 to 1. `jef_flint.sin(x)` of a numpy array adds about
15 ms for the conversion. `from_list` took 82 ms.

| | flint_array | numpy | ratio |
|---|---|---|---|
| `sin` | 57 ms | 9.8 ms | 5.8 |
| `exp` | 22 ms | 5.5 ms | 4.0 |
| `sqrt` | 11 ms | 1.3 ms | 7.9 |

With values from -100 to 100 the ratio was 2.5 for `sin` and 2.8 for `exp`.

Speed of the arithmetic, for a million float64 elements on 2026-12-26 (best of 30): `a + b`
took 3.1 ms and `a * b` 4.5 ms, where plain numpy took 1.35 ms for each.
`from_numpy` took 9 ms, and `.lb` almost nothing.
