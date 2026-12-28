# Goal: elementary functions in Python

**Status: approved by jef on 2026-12-26.**
Base branch: `dev`. Slug: `python-elementary`. Spend cap: **$15**.

Read `AGENTS.md`, `notes/elementary-functions.md`, `notes/nd-arrays.md` and the
binding in `crates/jef-flint-py/src/` first.

## The goal

The core's elementary functions can be used from Python, on `flint` and
`flint_array`, as methods and as functions of the module:

```python
>>> import math, numpy as np, jef_flint
>>> from jef_flint import flint, flint_array
>>> flint(math.pi).sin() == 0
True
>>> jef_flint.sin(math.pi) == 0      # a number becomes a flint
True
>>> jef_flint.sin([0, math.pi]) == 0      # a list becomes a flint_array
array([ True,  True])
>>> jef_flint.sqrt(np.array([1.0, 4.0]))      # and so does a numpy array
[1.0, 2.0]
>>> flint(3) ** 2 == 9
True
```

## The functions

Names are those of Python's `math`:

- **One argument:** `sqrt`, `cbrt`, `exp`, `exp2`, `expm1`, `log2`, `log10`,
  `log1p`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`,
  `asinh`, `acosh`, `atanh`.
- **`log(x)`** is the natural logarithm (`ln` in the core), and **`log(x, base)`**
  takes any base.
- **Two arguments:** `atan2(y, x)` and `hypot(x, y)`.
- As methods, the first argument is the object: `a.sin()`, `a.log()`,
  `a.log(base)`, `y.atan2(x)`, `x.hypot(y)`.
- **Powers and absolute values** only through Python itself: `a ** b`,
  `pow(a, b)` and `abs(a)`. `**` also works with a number or an ndarray on the
  left. `pow` with three arguments raises `TypeError`.

There is no `jef_flint.pow` or `jef_flint.abs`: nothing in `__all__` may have the
name of a Python builtin, so that `from jef_flint import *` replaces none.

## Rules

**What a function accepts,** in every argument, also the second one of a method:

- a `flint` or `flint_array`, as it is
- anything that `flint()` accepts, by the same rules, which gives a `flint`
- a numpy array that `from_numpy` accepts, by the same rules, which gives a
  `flint_array`
- a list or tuple, which gives a `flint_array` by the rules below
- anything else raises `TypeError`

**Two arguments** need the same shape, or one of them is a single number.
Different shapes raise `ValueError`. Two scalars give a `flint`, anything else a
`flint_array`.

**Lists:** `flint_array.from_list(x)` is new, and the functions use the same
conversion.

- Nested lists give more dimensions: `[[1, 2], [3, 4]]` has shape `(2, 2)`. Tuples
  count as lists, at every level.
- Each element converts as `flint()` would convert it. So in `[1, 0.1, flint(2)]`
  the 1 stays exact, where `np.array([1, 0.1])` would make it a float first.
- `[]` has shape `(0,)`, and `[[], []]` has shape `(2, 0)`.
- Levels of different length or depth raise `ValueError`, and so do more than 8
  dimensions, which also stops a list that contains itself.
- Arrays inside a list raise `TypeError`.
- Operators keep refusing lists: `a + [1, 2]` stays a `TypeError`.

**Results** are those of the core, bit for bit. Outside the domain they are NaN,
as in the core. No function raises for a value, unlike `math.sqrt(-1)`. The one
exception is an int too large for a float, which raises `OverflowError` as in
`flint()`.

**numpy's own functions** stay as they are: `np.sin(a)` raises `TypeError`.

## Deferred by jef: two cases of `**`

These give NaN in the core today, and **stay as they are in this run**:

1. `flint(-2) ** 2.0`: the float 2.0 becomes an interval around 2, which is no
   longer a whole number.
2. `flint(0.0) ** 0.5`: the float 0.0 becomes an interval that reaches just below
   zero, where fractional powers don't exist.

jef leans towards counting a whole-number float exponent as exact, and towards
using only the part of the base from 0 up, as `sqrt` does. But jef wants to think
both through in a run of their own, from two sides:

- what someone who comes from real analysis would expect of these functions
- the present behaviour that an interval across the edge of a function's domain
  is cut to the part inside

Record this in `backlog.md`, under Next, and in `notes/elementary-functions.md`,
with both examples and jef's leaning. List any related case that turns up in the
same entry, without deciding it. Say in the docstring or README that these two
give NaN for now. Don't write a test that requires the NaN, so that the later run
is free to change it.

## How

Guidance, not requirements:

- **Core first.** Give the `ND` types the functions: owned arrays and views, with
  strides, and for the two-argument ones the same shape or a scalar on either
  side. They loop over the scalar functions, as the flat arrays do. Follow the
  `ND` arithmetic for style and for how differing shapes are handled.
- **The binding only translates.** `operand.rs` already has what scalar and array
  share, and the functions can be made by a macro from one list of names, for the
  methods and the module.
- A conversion can run Python code, so don't hold an array's lock during it.

## Constraints

- `math.rs`, `math_lib.rs` and the version of `pxfm` don't change, so the survey
  need not be repeated. If a function turns out to be wrong, stop and report it in
  the summary; don't fix it silently.
- Existing results and the public API of the core and the Python package stay the
  same, except for what is added here. No existing test is changed or removed.
- No new dependency. Still one abi3 wheel, for `numpy>=1.23.2`.
- No Rust panic may reach Python.
- Don't reformat or clean up code this work doesn't touch.
- Work in the worktree and push only the agent branch. Don't edit `.devcontainer/`
  or `.github/workflows/`.

**Out of scope:** any change to the rules of powers, broadcasting, `np.sin(a)`,
numpy's names such as `arcsin`, flint constants such as π, `erf`, SIMD versions,
f32 arrays, reductions, lists in operators, type stubs, CI and releases.

## Definition of done

- Everything under "The functions" and "Rules" works and is tested:
  - Every function, on a `flint`, against known values and against `math`, so that
    a name wired to the wrong function is found.
  - The module function, the method, and each element of an array give the same
    bounds, bit for bit, for every function.
  - Each kind of input, for one and two arguments: flint, float, int, numpy
    scalar, float32, float64 and integer arrays, lists, nested lists, tuples,
    0-dimensional and empty arrays.
  - `jef_flint.sin(math.pi) == 0` is `True`.
  - The errors: unsupported types, differing shapes, uneven lists, a list that
    contains itself, and arrays in a list.
  - No name in `__all__` is a Python builtin.
- In the core, the `ND` functions give the scalar results bit for bit, also for
  views with strides, and are tested for f32 and f64.
- `cargo test --workspace` and `uv run pytest` pass. `cargo clippy --workspace`
  shows no more than the 6 baseline warnings. `cargo fmt --check -p jef-flint-py`
  is clean, and so are new files.
- **The full Python suite passes on one and the same wheel,** in clean
  environments outside the repo, with numpy 1.23.2 on Python 3.11, numpy 2.0 on
  Python 3.12, and the newest numpy 2 on Python 3.14.
- Every function has a docstring that `help()` shows, with its domain where it has
  one.
- Documents are updated:
  - `README.md`: a short example, how numbers, arrays and lists convert, and that
    integers stay exact while floats are widened: `acosh(1.0)` is about
    `[0, 2.1e-8]`, `acosh(1)` is 0 within rounding.
  - `AGENTS.md`: status, layout and test counts.
  - `notes/nd-arrays.md`: the reasons for the choices above.
  - `notes/elementary-functions.md`, `backlog.md` and `changelog.md`, including the
    deferred cases.
  - `crates/jef-flint/notes.md`: the TODO list.
- The summary gives the time of `sin`, `exp` and `sqrt` on a million elements next
  to plain numpy.
- The branch is pushed with a pull request to `dev`, not merged.
