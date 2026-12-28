# Changelog

Dated history, newest first. Written by the `close-chunk` skill.

## 2026-12-28: release 0.1.0

- **jef-flint 0.1.0 is published,** the Python package on [PyPI](https://pypi.org/project/jef-flint/) and the crate on
  [crates.io](https://crates.io/crates/jef-flint), so the name belongs to the project on both. There is also a
  [GitHub release](https://github.com/jefwagner/jef-flint/releases/tag/v0.1.0).
- **The documentation site is live** at <https://jefwagner.github.io/jef-flint/>.
- **The way to publish works:** a trial version went to TestPyPI first, and the tag `v0.1.0` then published to PyPI.

## 2026-12-28: lists in all operators

- **A list or tuple can stand on either side of every operator** of `flint` and `flint_array`, and can be assigned
  (`a[0:2] = [5, 6]`) and given to `dot`. It is read as by `from_list`. Before, `a == [1, 2]` was silently `False`, and `x += a`
  appended the flints to a list `x`.
- **`+a`** works, and gives an independent copy.

Tests: 1487 in Python, and 4 that build the site.

## 2026-12-28: documentation site

- **A site for the Python package,** with a tutorial, guides, a reference, and pages for those who come from numpy or
  numpy-flint. All its examples are tested. It goes live with the merge into `main` on release day.
- **`docs.yml`** builds it for every PR and publishes it.
- **The README is shorter,** and links to the site.

Tests: 878 in Python, and 4 that build the site.

## 2026-12-28: CI and publishing

- **Workflows for GitHub Actions** build and test the wheels on Linux (x86-64 and ARM), macOS (Intel and
  Apple Silicon) and Windows, and try the newest nightly. All of it passes, also the sample
  of the elementary functions on every platform. The upload has not been tried yet.
- **`release.yml`** publishes to TestPyPI when started by hand on `main`, and to PyPI for a tag `v*` on `main`.
- **`ci/`** has the scripts for this. `notes/ci.md` describes it.

Tests: 532 and 8 doc tests in Rust, 861 in Python, and 20 for the scripts.

## 2026-12-28: ready for 0.1.0

- **Both packages can be published:** `cargo publish --dry-run` passes, and the wheel and the source
  package have complete details. `notes/releasing.md` has the steps.
- **The creation macros work outside the crate,** such as `flint64!` and `flint64_vec!`. Before, they
  needed private fields, unstable features or an import.
- **Licences** of all the code in the wheel are in `THIRD-PARTY-LICENSES.md`.
- **Installing from source** picks the right nightly by itself.
- Every public item of the crate is described, and its README is new. `add` and `uiadd` are gone.

Tests: 532 and 8 doc tests in Rust, and 861 in Python.

## 2026-12-27: pickling and copying

- **Flints and flint arrays can be pickled,** with every protocol and bit for bit, also between
  numpy 1 and 2. So they work with `multiprocessing`.
- **`a.copy()`, `copy.copy` and `copy.deepcopy`** work. An array and its copy share the bounds
  until one of them is changed.
- **`flint.from_bounds(lb, ub)`** makes a flint with exactly these bounds, and Rust has
  `Flint::from_bounds`.

Tests: 534 in Rust and 858 in Python.

## 2026-12-27: `dot` and `@`

- **`a @ b`** by numpy's rules, also with numpy arrays and stacks of matrices, and
  **`a.dot(b)`** for one and two dimensions.
- **The results stay narrow,** because the rounding errors of the products are tracked too:
  2 ULP for a million exact products.
- **The processor's FMA** is used if it has one. The results are the same without.
- **In Rust:** `dot` and `matmul` on the `ND` types, and `Shape::matmul`.

Tests: 533 in Rust and 747 in Python.

## 2026-12-27: indexing with masks and integer arrays

- **`a[a > 0]`, `a[[0, 2]]`, `a[rows, cols]` and `a[:, None]`** work, to read and to assign, by
  numpy's rules.
- **A mask is about what is certain:** `a[a == 0]` has the elements that could be 0. `<`, `==`
  and `>` split an array into three parts.
- **A single `True` or `False`** is still refused, unlike in numpy.
- **In Rust:** `select` along an axis and `select_mask`, and the same for writing with
  `fill_select`, `assign_select`, `fill_mask` and `assign_mask`.

Tests: 513 in Rust and 732 in Python.

## 2026-12-27: `sum` and the other reductions

- **`sum`, `prod`, `mean`, `min` and `max`** of a `flint_array`, with numpy's `axis` and
  `keepdims`. `np.sum(a)` and the like work too.
- **`sum` stays narrow:** a million exact numbers give an interval 2 ULP wide, where `+` one
  by one gives 1.3 million ULP. `notes/summation.md` explains how it can still contain the
  exact sum.
- **`min` and `max`** give the interval of the true minimum or maximum, which needn't be an
  element of the array.

Tests: 497 in Rust and 700 in Python.

## 2026-12-27: numpy's broadcasting, and the truth value of a flint

- **Arrays of different shapes** combine by numpy's rule: `(100, 3)` with `(3,)` works,
  for operators, comparisons, `log`, `atan2`, `hypot` and assignment.
- **`a += b`** makes a new array, so `a` can get a bigger shape. numpy raises an error.
- **A result too large for memory** raises `MemoryError`.
- **`bool(a)` of a flint** is `a != 0`: `False` if it could be 0. It was always `True`.

Tests: 468 in Rust and 674 in Python.

## 2026-12-26: one rule for division, `log` and powers

`1 / [0, 4]` is now `[1/4, inf]`, and `log(2, 0.0)` is just below 0 instead of NaN.

- **The rule:** cut the inputs to the pairs that have an answer. If there are none, as in
  `1/0`, the result is `[-inf, inf]`, "no information".
- **`flint(0) / b`** is 0 if `b` contains any nonzero number.
- **`flint(0) ** -2`** and other negative powers of exactly 0 are `[-inf, inf]`.
- **The laws of arithmetic are tested:** they hold with `==`, also around 0.
  `notes/arithmetic.md` says why, and where they break down.
- **Speed:** dividing arrays takes 15% less time without zeros in the divisor. Dividing f64
  scalars takes 10% more.

Tests: 451 in Rust and 618 in Python.

## 2026-12-26: powers of numbers around and below zero

`flint(-2) ** 2.0` is now 4 and `flint(0.0) ** 0.5` is 0. Both were NaN.

- **The rule:** base and exponent are cut to the pairs that have a real answer. For
  negative numbers, those are the integers in the exponent. The result is NaN only
  if there are none.
- **0 to a negative odd power** is `[-inf, inf]`, like `1/flint(0)`.
- **No power is rounded across 0** any more, and powers of exactly 0 are exact.
- **Speed:** exact exponents of positive numbers take about 30% less time. Powers of
  negative numbers take up to 1.7 times as long.

The reasons are in `notes/elementary-functions.md`.

Tests: 433 in Rust and 613 in Python.

## 2026-12-26: elementary functions in Python

`jef_flint.sin(math.pi) == 0` is now `True`. The core's elementary functions work
from Python, on `flint` and `flint_array`.

- **Functions and methods:** `jef_flint.sin(x)` and `a.sin()`, with the names of
  Python's `math`. The functions also take numbers, numpy arrays and lists.
- **Powers and absolute values:** `a ** b`, `pow(a, b)` and `abs(a)`.
- **`flint_array.from_list`** makes an array from nested lists. Ints stay exact.
- **In the core,** the n-dimensional types have the functions too.
- **Deferred:** `flint(-2) ** 2.0` and `flint(0.0) ** 0.5` give NaN for now. See
  `backlog.md`.

Tests: 423 in Rust and 609 in Python.

## 2026-12-26: elementary functions that contain the exact answer

Every elementary function in the core now returns an interval that holds the
exact answer, as far as a large survey can show. Before, many did not.

- **A new library:** `pxfm`, in pure Rust, replaces the platform's functions,
  which were off by more than 1 ULP for `log10`, `sinh`, `tanh` and others.
  Rust's own `atanh` was wrong in the eighth digit close to -1.
- **Logic errors fixed** in `sin`, `cos`, `tan`, `powf`, `log`, `atan2`, `asin`
  and `acos`, and for infinite bounds.
- **A survey** compares every function with CORE-MATH and mpmath. A small part of
  it runs with the normal tests.
- **Speed** is about the same on average. `sin` and `cos` take up to 1.9 times as long, `powf` up to 2.0 and f32 `hypot` 2.1.

The rules and the measurements are in `notes/elementary-functions.md`.

Tests: 367 in Rust and 455 in Python.

## 2026-12-26: flint arrays in Python, with numpy import and export

`jef_flint.flint_array` is an n-dimensional array of flints that is made from
numpy arrays and gives its bounds back as numpy arrays.

- **Import:** `from_numpy` puts an interval around each number, and
  `from_bounds` takes bounds as they are.
- **Export:** `.lb` and `.ub` are read-only numpy arrays that share memory and
  keep their values when the flint array changes.
- **Use:** indexing, assignment, reshaping, `+ - * /` and comparison, for the
  same shape or a single number, also mixed with plain numpy arrays. Slices
  are copies.
- **The scalar `flint` takes numpy scalars** such as `np.int64` and
  `np.float32`, and `ndarray * flint` gives a `flint_array`.
- **numpy is now a dependency,** from 1.23.2. One wheel was tested with numpy
  1.23.2, 2.0.2 and 2.5.5.

Tests: 351 in Rust and 455 in Python.

## 2026-12-26: n-dimensional arrays in the core

The core crate has arrays that carry a shape, ready to be bound to Python as
the counterpart of numpy's ndarray. Python can't reach them yet.

- **New types:** `FlintNDArray` (inline), `FlintNDVec` (heap), and
  `FlintNDView` and `FlintNDViewMut` (borrowed, with strides). They can be
  reshaped, sliced, transposed, assigned to, compared and printed.
- **Arithmetic and comparison** take the same shape or a scalar, and give the
  same bounds as the scalar operators, bit for bit.
- **`[-inf, inf] * 0` is now `[-inf, inf]`,** not NaN, so
  `(flint(1)/0)*0` no longer loses the exact result (decision 14). Array
  multiplication became about 7% slower.
- **The Python design is settled** and recorded in `notes/nd-arrays.md`.

Tests: 351 in Rust and 78 in Python.

## 2026-12-26: the three core bugs are fixed

Scalar and array `+ - * /` now keep the exact result inside the bounds under
overflow and division by zero, and negative flints print short.

- **Overflow:** `flint(1e308)*10.0` is `[1.797e308, inf]`, not `[inf, inf]`.
  A stored infinity now means "too big for a float", so `flint(inf)` has the
  same bounds.
- **Division by an interval that contains zero** gives `[-inf, inf]`, also
  when zero is only one of its bounds. The scalar and all the array types
  follow one rule; 20 copies of the array code became one helper and the
  scalar operator.
- **Negative numbers** print as `-` and their mirror image: `flint(-1.5)`
  prints `-1.5`.
- **Left for later, in `backlog.md`:** a benchmark of a tighter division
  range, and containment in the elementary functions. `tan`, `powf` and `log`
  have bugs found by reading, and jef pointed out that C math libraries don't
  guarantee 1 ULP, which is all the core allows for.

Tests: 257 in Rust and 78 in Python, with no expected failures left.

## 2026-12-25: a new repo and its first Python binding

Brief: `brief-2026-12-25-new-repo.md`

jef-flint now has its own repo, split from numpy-flint's `rust/` directory,
and works from Python: `from jef_flint import flint` gives a scalar for which
`flint(0.2)*3 == flint(0.6)`.

- **The repo stands alone,** with its own `AGENTS.md`, README and backlog.
  The decisions it starts from are in `notes/decisions.md`.
- **The core crate is `jef-flint`,** in `crates/jef-flint/`. The code moved
  unchanged; the one addition is public access to a flint's bounds.
- **The Python package builds as one wheel** for Python 3.11 and later, from
  a thin PyO3 crate.
- **`jef_flint.flint` is an immutable scalar** with arithmetic, negation and
  comparison. Its containment is checked against exact fractions.
- **Three core bugs were found and left for the next session,** as jef
  decided: division by an interval that contains zero and overflow both break
  containment, and negative numbers print long. Strict `xfail` tests pin them,
  and they are at the top of `backlog.md`.
- **numpy-flint 0.4.0 has the same division bug,** and two smaller ones of its
  own. The comparison is in `notes/first-binding.md`, with what the array
  design should know.

Tests: 233 in Rust; in Python, 70 passed and 3 expected failures. The
development build was checked on Python 3.12, the wheel on 3.11 and 3.14.
