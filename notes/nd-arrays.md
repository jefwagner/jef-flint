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
- **Broadcasting is a view with stride 0** along each repeated axis (decision 18).
  Only shared views can repeat elements: in a mutable one, two indices would be the
  same element. The two owned `FlintNDArray`s of an operator still need the same shape,
  because the size of the result is fixed at compile time.
- **Repeated operands are copied in blocks** of about 1000 elements for the arithmetic.
  A full copy needs new memory, and that took longer than the arithmetic: up to 7 times
  as long as equal shapes for f32, and now 1.5 times.
- **`from_bounds` rejects `[inf, inf]` and `[-inf, -inf]`:** infinity means
  "too big for a float", so such a pair contains no number. The operators
  never produce one.
- **`None` or panic:** constructors, reshape, `get` and slicing return `None`.
  Operators, comparisons and `assign` can't, so they panic if shapes don't fit.
  A binding must check first, with `Shape::broadcast` and `can_be_assigned_to`.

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
- **A result too large for memory raises `MemoryError`.** Rust aborts the process if
  it can't get memory, and two small arrays can now ask for a huge result. So
  `broadcast_shape` first reserves the memory and gives it back. On Linux that catches
  only sizes the system refuses at once, as with numpy.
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

Broadcasting with float64 on 2026-12-27 (best of 30):

| Shapes | `a + b` | `a * b` | `a == b` | numpy `x + y` |
|---|---|---|---|---|
| `(1000, 1000)` twice | 3.1 ms | 4.5 ms | 1.7 ms | 1.4 ms |
| `(1000, 1000)` and `(1000,)` | 4.4 ms | 6.1 ms | 3.7 ms | 1.5 ms |
| `(1000, 1000)` and `(1000, 1)` | 4.5 ms | 6.2 ms | 3.4 ms | 1.6 ms |
| `(333333, 3)` twice | 3.1 ms | 4.4 ms | 1.6 ms | 1.3 ms |
| `(333333, 3)` and `(3,)` | 7.8 ms | 9.4 ms | 5.4 ms | 2.7 ms |

A short last axis is slower, because the copies are made row by row. numpy is slower
there too.

The reductions `sum`, `prod`, `mean`, `min` and `max` (2026-12-27):

- **How `sum` stays narrow** is in `notes/summation.md`.
- **Two ways through the array.** If the last axis is reduced, each result is calculated by
  itself, with 8 lanes. Otherwise whole rows are added up, 256 results at a time, so
  that the memory is read in order. Axes of length 1 don't count.
- **The shape decides which, never the strides,** so a view gives the same bits as its
  copy. A sum along an axis can differ in the last bits from the sum of that slice.
- **The core has `sum()` and `sum_axes(&[usize])`.** `Shape::reduced` gives the shape, also
  with the reduced axes kept.
- **`dtype` and `out` exist only for `np.sum(a)`,** which passes them as `None`.
- **As in numpy,** `min` raises for `(0, 0)` along axis 1, although the result would be
  empty. An array without dimensions accepts axis 0 and -1, also for `mean`, where
  numpy refuses it.

Speed from Python for a million float64 elements (best of 5), in ms:

| Shape and axis | `sum` | `prod` | `mean` | `min`, `max` |
|---|---|---|---|---|
| all | 3.1 | 6.7 | 3.1 | 1.2 |
| `(1000, 1000)`, axis 0 | 3.6 | 5.3 | 3.6 | 1.8 |
| `(1000, 1000)`, axis 1 | 3.2 | 4.1 | 3.3 | 1.3 |

Short axes are slower: `sum` of `(333333, 3)` takes 12 ms along axis 0 and 22 ms along axis 1,
where numpy takes 5 and 6 ms.

`dot` and `@` (2026-12-27), in `product.rs`:

- **How they stay narrow** is in `notes/summation.md`.
- **The shapes follow numpy's `@`.** The last two axes are the matrices and the others
  broadcast. An array with one axis is a row on the left and a column on the right. `Shape::matmul`
  has the rule, so the binding can raise its errors first. The result never has more than
  8 dimensions, because the operands don't.
- **Eight columns side by side.** They are copied, so that the memory is read in order. For the
  last columns, if there are only a few and they are long, each one is a `dot`, with eight
  products side by side.
- **The shape decides which, never the strides,** so a view gives the same bits as its copy. An
  element of `a @ b` can differ in the last bits from the `dot` of its row and column.
- **Every function in the loops must be `inline(always)`.** Only then does the compiler make a
  second version of it with the processor's FMA. Without it, the result is still right, but
  slow.
- **Different from numpy:** a scalar beside `@` raises `TypeError`, not `ValueError`, and
  `a.dot(2)` is refused. For `x @= b` with a numpy array `x`, numpy raises `TypeError` without
  asking `flint_array`; `x = x @ b` works.

Speed from Python for float64:

| | time | for each product | numpy |
|---|---|---|---|
| `dot` of 1000 | 5.3 µs | 5.3 ns | 1.5 µs |
| `dot` of a million | 5.1 ms | 5.1 ns | 0.05 ms |
| `(3, 3) @ (3, 3)` | 1.9 µs | 69 ns | 1.7 µs |
| `(100, 100) @ (100, 100)` | 5.3 ms | 5.3 ns | 0.07 ms |
| `(1000, 1000) @ (1000,)` | 5.3 ms | 5.3 ns | 0.03 ms |
| `(1000, 1000) @ (1000, 1000)` | 5.2 s | 5.2 ns | 0.015 s |

numpy uses several cores for the large ones, and this uses one.

Indexing with arrays (2026-12-27), in `select.rs` of both crates:

- **Reading:** numpy indexes the two exported bounds with the same key.
- **Writing:** numpy says where the elements are, and the core writes them. For each axis,
  numpy indexes the numbers of that axis, broadcast to the shape of the array, which takes no
  memory for each element. Times the strides and added up, these are the positions. numpy never
  writes into the array's memory.
- **A shortcut for the plainest keys:** one mask, or one integer array with one axis, with
  only `:` beside it. These go to the core's `select`. For the others, numpy's results have to
  be copied once more, and a mask is searched twice. The shortcut made a mask 2 times and
  `a[:, order]` 2 to 4 times as fast. Anything wrong or unusual still goes to numpy, which
  also gives the error.
- **A key is made safe first.** Each `__index__` is called once, and arrays are copied if
  numpy uses them more than once. Otherwise another thread could change one between the
  two bounds.
- **`write` must find the data unshared,** or it copies the whole array. A temporary
  `self.data()` in the same statement was enough to cause that.
- **A selection without axes** is not the same as one element: numpy turns arrays without
  axes into scalars in arithmetic, so this is looked at before the positions are added up.

Speed from Python for float64 (best of 7), in ms. Assigning is with an array:

| Key | read | numpy | assign | numpy |
|---|---|---|---|---|
| mask, half of `(1000, 1000)` | 10.5 | 5.3 | 4.0 | 5.2 |
| 1000 random rows of it | 2.4 | 1.1 | 3.7 | 0.9 |
| 1000 random columns of it | 7.8 | 3.5 | 6.2 | 16 |
| 500,000 random elements of a flat million | 10.1 | 3.4 | 11.7 | 3.0 |
| 1000 pairs `a[rows, cols]` | 0.043 | 0.005 | 0.069 | 0.005 |
| 2 elements of a flat million | 0.007 | 0.001 | 0.007 | 0.001 |

Writing with a key that has no shortcut takes time in proportion to the longest axis.

Pickling (2026-12-27), in `pickle.rs` of the binding. A pickle says which function to call for
loading, and with which arguments:

- **A flint:** `jef_flint._flint_from_pickle(lb, ub)`, with two Python floats.
- **An array:** `jef_flint._array_from_pickle(1, shape, lb, ub)`.
  - `1` is the number of this format. For any other number loading raises `ValueError`.
  - `shape` is a tuple of integers, at most 8.
  - `lb` and `ub` are the bounds as float64, little-endian, in row-major order, 8 bytes for
    each element and nothing else. They are `bytes`, or from protocol 5 on a `PickleBuffer`, which
    pickle writes as `bytes` itself unless there is a `buffer_callback`.

What to keep in mind when changing it:

- **After the first release, the two names and what they do with these arguments can't change,**
  because old pickles use them. A new format gets a new number, and the old one still has to load.
  `tests/test_pickle.py` has stored pickles for that: add to them, never replace them.
- **The functions say that their module is `jef_flint`,** or pickle would write the name of the
  compiled module, `jef_flint._jef_flint`.
- **Both bounds come from one snapshot** of the array, so a write can't fall between them.
- **Loading always copies,** and accepts any contiguous buffer. PyO3 marks its way to read a
  buffer without copying as unsound, because other code could change it meanwhile. So the bytes are
  copied once more.
- **On a big-endian machine** the bytes are swapped, and never go out of band. This is not
  tested, because there is no such machine here.

Copies share the bounds through the `Arc`, as `.lb` and `.ub` do. The first write to an array
whose bounds are shared copies them all, in `Arc::make_mut`.

Speed for a `(1000, 1000)` array, which has 16 MB of bounds, in ms:

| | `flint_array` | numpy, 16 MB |
|---|---|---|
| `pickle.dumps`, protocol 5 | 11 | 10 |
| `pickle.dumps`, protocol 4 | 14 | 11 |
| `pickle.loads` | 20 | 1.4 |
| `a.copy()` | 0.0001 | 1.3 |

Loading checks each pair of bounds and copies twice, where numpy keeps the memory that pickle
made. `a.copy()` takes 0.1 µs for any size.
