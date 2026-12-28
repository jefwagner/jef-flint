# Unsupervised run: flint arrays in Python (2026-12-26)

**Status: done.** Every condition in the goal
(`notes/goal-2026-12-26-nd-python.md`) is met.

```python
>>> a = flint_array.from_numpy(np.array([[0.1, 0.2], [0.3, 0.4]])) * 3
>>> (a == np.array([[0.3, 0.6], [0.9, 1.2]])).all()
True
```

## What was done

- **`jef_flint.flint_array`:** `from_numpy`, `from_bounds`, `.lb`, `.ub`,
  indexing, assignment, `reshape`, `.T`, iteration, `+ - * /`, negation and all
  six comparisons, also mixed with plain ndarrays.
- **The scalar `flint` takes numpy scalars,** and `ndarray * flint` gives a
  `flint_array`.
- **numpy is a dependency,** `>=1.23.2`. `uv.lock` holds 2.5.5 for Python 3.12
  and later, and 2.4.6 for 3.11.
- The core crate did not change.

## Test results

- `cargo test --workspace`: 351 passed. `uv run pytest`: 455 passed (78
  before), on numpy 2.5.5.
- **One and the same wheel** passed all 455 tests, with warnings as errors, on:
  - Python 3.11 with numpy 1.23.2
  - Python 3.12 with numpy 2.0.2
  - Python 3.14 with numpy 2.5.5
- `cargo clippy --workspace`: the 6 baseline warnings. The binding is
  rustfmt-clean. No existing test was changed.

## Speed

A million float64 elements, best of 30 runs:

- `a + b`: 3.1 ms, against 1.35 ms for plain numpy
- `a * b`: 4.5 ms, against 1.35 ms
- `a == b`: 1.7 ms
- `from_numpy`: 9 ms, which copies the data more than once
- `.lb`: almost nothing, because it doesn't copy

## Please check in review

- **`==` with an unsupported numpy value raises `TypeError`,** for example
  `flint(1) == np.True_`. The goal asked for this, but `flint(1) == "1"` still
  gives `False`.
- **Iteration uses the array as it was when the loop began,** also if the loop
  assigns to it. Numpy would show the changes.
- **`copy.copy(a)` fails,** because pickling was out of scope. `a[...]` makes a
  copy.
- **`unsafe` code** is only in `export.rs`, which fills in the buffer that numpy
  reads. The comments there say why it is sound.

## What was learned

- **Testing numpy 1 paid off.** Numpy 1.23 can mark data as explicitly
  little-endian, and PyO3 0.30.1 refuses that. It showed only there, and is
  fixed. By PyO3's source, it would also misread big-endian data as native, so
  numpy now converts the byte order first. It is worth reporting upstream, and
  is in the backlog.
- **The array's data is behind a lock.** With PyO3's own borrow check, an index
  object that used the array caused a wrong error, and threads could have too.

## Next steps

1. Review and merge this PR.
2. Choose what is next from `backlog.md`: the containment bugs in the
   elementary functions, broadcasting, or more for `flint_array` such as `sum`
   and building one from a list.

## Spend

Not metered: this run used Claude Code.

## For the catalog

- jef-flint has n-dimensional arrays in Python, with numpy import and export,
  tested on numpy 1.23.2 to 2.5.5. Nothing is released yet.
- On a million elements, `+` takes about 2.3 times as long as plain numpy, and
  `*` about 3.3 times.
